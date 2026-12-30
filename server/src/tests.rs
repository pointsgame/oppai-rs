use super::*;
use crate::db::Db;
use oppai_initial::initial::InitialPosition;
use std::time::Duration;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

fn shared() -> Arc<SessionShared> {
  shared_with_issuer("https://example.invalid".to_string())
}

fn shared_with_issuer(issuer_url: String) -> Arc<SessionShared> {
  Arc::new(SessionShared {
    db: db::InMemoryDb::default(),
    http_client: reqwest::Client::new(),
    cookie_key: Key::generate(),
    oidc: config::OidcConfig {
      issuer_url: openidconnect::IssuerUrl::new(issuer_url).unwrap(),
      client_id: openidconnect::ClientId::new("test".to_string()),
      client_secret: None,
      redirect_url: openidconnect::RedirectUrl::new("https://example.invalid/".to_string()).unwrap(),
    },
    provider_metadata: std::sync::Mutex::new(None),
    shutdown: CancellationToken::new(),
    tasks: TaskTracker::new(),
  })
}

const RED_WINS: message::GameResult = message::GameResult::Win {
  winner: Player::Red,
  reason: message::WinReason::Resigned,
};

/// Saves a game without an increment.
async fn save_game(
  shared: &SessionShared,
  red: Uuid,
  black: Uuid,
  age: Duration,
  total: Duration,
  moves: &[(u32, u32, u64)],
) -> Uuid {
  let time = GameTime {
    total,
    increment: Duration::ZERO,
    control: message::TimeControl::Fischer,
  };
  save_game_with_time(shared, red, black, age, time, moves).await
}

/// Saves a 16x16 game with a cross opening started `age` ago, with the given
/// moves after the opening, each `(x, y, milliseconds after the start)`.
async fn save_game_with_time(
  shared: &SessionShared,
  red: Uuid,
  black: Uuid,
  age: Duration,
  time: GameTime,
  moves: &[(u32, u32, u64)],
) -> Uuid {
  let id = Uuid::new_v4();
  let start = SystemTime::now() - age;
  let mut rng = make_rng::<StdRng>();
  let mut player = Player::Red;
  let mut db_moves = Vec::new();
  let opening = InitialPosition::Cross.moves(16, 16, &mut rng);
  let rest = moves
    .iter()
    .map(|&(x, y, after)| ((x, y), start + Duration::from_millis(after)));
  for (i, ((x, y), timestamp)) in opening.into_iter().map(|m| (m, start)).chain(rest).enumerate() {
    db_moves.push(db::Move {
      game_id: id,
      player: player.into(),
      number: i as i16,
      x: x as i16,
      y: y as i16,
      timestamp: primitive(timestamp),
    });
    player = player.next();
  }
  shared
    .db
    .create_game(
      db::Game {
        id,
        red_player_id: red,
        black_player_id: black,
        start_time: primitive(start),
        width: 16,
        height: 16,
        total_time_ms: time.total.as_millis() as i64,
        increment_ms: time.increment.as_millis() as i64,
        time_control: time.control.into(),
        opening: db::Opening::Cross,
        opening_moves_count: 4,
        finish_time: None,
        result: None,
      },
      db_moves,
    )
    .await
    .unwrap();
  id
}

#[test]
fn result_color_is_the_loser() {
  let red_resigned = message::GameResult::Win {
    winner: Player::Black,
    reason: message::WinReason::Resigned,
  };
  assert_eq!(db::GameResult::from(&red_resigned), db::GameResult::ResignedRed);
  let red_grounded = message::GameResult::Win {
    winner: Player::Black,
    reason: message::WinReason::Grounded,
  };
  assert_eq!(db::GameResult::from(&red_grounded), db::GameResult::GroundedRed);

  for result in [
    db::GameResult::ResignedRed,
    db::GameResult::ResignedBlack,
    db::GameResult::GroundedRed,
    db::GameResult::GroundedBlack,
    db::GameResult::TimeOutRed,
    db::GameResult::TimeOutBlack,
    db::GameResult::DrawAgreement,
    db::GameResult::DrawGrounded,
  ] {
    assert_eq!(db::GameResult::from(&message::GameResult::from(result)), result);
  }
}

#[tokio::test]
async fn restores_unfinished_games() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;

  // Red moved 10 seconds after the start, then black offered a draw.
  let recent = save_game(
    &shared,
    red,
    black,
    Duration::from_secs(30),
    Duration::from_secs(60),
    &[(0, 0, 10_000)],
  )
  .await;
  shared
    .db
    .create_draw_offer(db::DrawOffer {
      game_id: recent,
      player: db::Color::Black,
      offer: true,
      moves_count: 5,
      timestamp: primitive(SystemTime::now()),
    })
    .await
    .unwrap();
  // Abandoned days ago.
  let old = save_game(
    &shared,
    red,
    black,
    Duration::from_secs(5 * 24 * 60 * 60),
    Duration::from_secs(60),
    &[],
  )
  .await;

  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();

  assert!(state.game(GameId(old)).is_none());
  let game = state.game(GameId(recent)).unwrap();
  let game_state = game.state.lock().await;
  assert_eq!(game_state.turn(), Player::Black);
  assert_eq!(game_state.red_time, Duration::from_secs(50));
  // The downtime isn't charged.
  assert_eq!(game_state.black_time, Duration::from_secs(60));
  assert!(game_state.last_move_time.elapsed() < Duration::from_secs(5));
  assert_eq!(game_state.draw_offer, Some(Player::Black));
}

#[tokio::test]
async fn restored_game_times_out() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;

  // Both have 10 seconds. Red spent 9.9 of them, black 0.1, so red is to
  // move with 0.1 seconds left.
  let moves = [(0, 0, 9_900), (15, 15, 10_000)];
  let id = save_game(
    &shared,
    red,
    black,
    Duration::from_secs(20),
    Duration::from_secs(10),
    &moves,
  )
  .await;

  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
  let game = state.game(GameId(id)).unwrap();
  assert_eq!(game.state.lock().await.red_time, Duration::from_millis(100));

  tokio::time::sleep(Duration::from_millis(500)).await;
  assert!(state.game(GameId(id)).is_none());
  assert!(game.state.lock().await.finished);
  assert_eq!(
    shared.db.get_game(id).await.unwrap().game.result,
    Some(db::GameResult::TimeOutRed)
  );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_rating_updates_are_not_lost() {
  const GAMES: usize = 50;
  let shared = shared();
  let alice = PlayerId(shared.db.create_bot("alice".to_string(), vec![0]).await.unwrap().id);
  let mut opponents = Vec::new();
  for i in 0..GAMES {
    let opponent = shared
      .db
      .create_bot(format!("bot{i}"), vec![i as u8 + 1])
      .await
      .unwrap();
    opponents.push(PlayerId(opponent.id));
  }

  // Alice wins all her games at once.
  let mut tasks = Vec::new();
  for opponent in opponents {
    let game = save_game(
      &shared,
      alice.0,
      opponent.0,
      Duration::ZERO,
      Duration::from_secs(60),
      &[],
    )
    .await;
    let shared = shared.clone();
    tasks.push(tokio::spawn(async move {
      shared
        .save_result(GameId(game), SystemTime::now(), &RED_WINS, None)
        .await
    }));
  }
  for task in tasks {
    task.await.unwrap().unwrap();
  }

  // All opponents are the same, so the order doesn't matter.
  let mut expected = Glicko2Rating::new();
  for _ in 0..GAMES {
    expected = glicko2(
      &expected,
      &Glicko2Rating::new(),
      &Outcomes::WIN,
      &Glicko2Config::default(),
    )
    .0;
  }
  let alice = shared.db.get_player(alice.0).await.unwrap();
  assert!(
    (alice.rating - expected.rating).abs() < 1e-6,
    "{} != {}",
    alice.rating,
    expected.rating
  );
  assert!((alice.deviation - expected.deviation).abs() < 1e-6);
}

#[tokio::test]
async fn result_is_saved_once() {
  let shared = shared();
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let minute = Duration::from_secs(60);
  let id = save_game(&shared, red, black, Duration::ZERO, minute, &[]).await;
  let now = SystemTime::now();

  let (player, _) = shared.save_result(GameId(id), now, &RED_WINS, None).await.unwrap();
  assert!(player.rating > 1500.0);
  assert_eq!(shared.db.get_player(red).await.unwrap().rating, player.rating);

  assert!(shared.save_result(GameId(id), now, &RED_WINS, None).await.is_err());
  assert_eq!(shared.db.get_player(red).await.unwrap().rating, player.rating);
}

#[tokio::test]
async fn shutdown_keeps_games_unfinished() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let minute = Duration::from_secs(60);
  let id = save_game(&shared, red, black, Duration::ZERO, minute, &[]).await;
  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
  assert_eq!(shared.tasks.len(), 1);

  shared.shutdown.cancel();
  shared.tasks.close();
  tokio::time::timeout(Duration::from_secs(5), shared.tasks.wait())
    .await
    .unwrap();
  assert_eq!(shared.db.get_game(id).await.unwrap().game.result, None);
}

#[tokio::test]
async fn shutdown_closes_connections() {
  let shared = shared();
  let state = Arc::new(State::default());
  let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
  let address = listener.local_addr().unwrap();

  let serve = |stream| {
    let session = Session::new(shared.clone(), make_rng::<StdRng>());
    shared.tasks.spawn(session.accept_connection(state.clone(), stream))
  };

  // One client is connected, another one never sends its handshake.
  let (client, session) = tokio::join!(
    tokio_tungstenite::connect_async(format!("ws://{address}")),
    listener.accept().map(|accepted| serve(accepted.unwrap().0)),
  );
  let (mut client, _) = client.unwrap();
  assert!(matches!(client.next().await, Some(Ok(Message::Text(_)))));
  let (_silent, _) = tokio::join!(
    TcpStream::connect(address),
    listener.accept().map(|accepted| serve(accepted.unwrap().0)),
  );

  shared.shutdown.cancel();
  shared.tasks.close();
  let Some(Ok(Message::Close(Some(frame)))) = client.next().await else {
    panic!("the connection must be closed with a reason");
  };
  assert_eq!(frame.code, CloseCode::Restart);
  tokio::time::timeout(Duration::from_secs(1), shared.tasks.wait())
    .await
    .unwrap();
  session.await.unwrap().unwrap();
  assert!(state.with(|state| state.connections.is_empty()));
}

#[tokio::test]
async fn silent_clients_are_disconnected() {
  let shared = shared();
  let state = Arc::new(State::default());
  let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
  let address = listener.local_addr().unwrap();

  let connect = async || {
    let (client, session) = tokio::join!(
      tokio_tungstenite::connect_async(format!("ws://{address}")),
      listener.accept().map(|accepted| {
        let session = Session::new(shared.clone(), make_rng::<StdRng>());
        tokio::spawn(session.accept_connection(state.clone(), accepted.unwrap().0))
      }),
    );
    let (mut client, _) = client.unwrap();
    assert!(matches!(client.next().await, Some(Ok(Message::Text(_)))));
    (client, session)
  };
  let (mut responding, responding_session) = connect().await;
  // Its connection stays open, but nobody reads from it.
  let (_silent, silent_session) = connect().await;

  let start = Instant::now();
  let mut pings = 0;
  while start.elapsed() < CLIENT_TIMEOUT * 3 {
    if let Message::Text(message) = responding.next().await.unwrap().unwrap() {
      assert_eq!(message.as_str(), r#"{"command":"Ping"}"#);
      pings += 1;
    }
  }

  assert!(pings > 5);
  assert!(!responding_session.is_finished());
  assert!(silent_session.is_finished());
  assert!(silent_session.await.unwrap().is_err());
  assert_eq!(state.with(|state| state.connections.len()), 1);
}

/// Makes a move and returns the live clocks after it.
async fn put_point(shared: &Arc<SessionShared>, state: &Arc<State>, id: Uuid, player: Uuid, x: u32) -> (f64, f64) {
  let mut session = Session::new(shared.clone(), make_rng::<StdRng>());
  session.player_id = Some(PlayerId(player));
  session
    .put_point(state, GameId(id), message::Coordinate { x, y: 0 })
    .await
    .unwrap();
  let game = state.game(GameId(id)).unwrap();
  let game_state = game.state.lock().await;
  assert_eq!(game_state.last_move_time.elapsed().as_secs(), 0);
  (game_state.red_time.as_secs_f64(), game_state.black_time.as_secs_f64())
}

#[tokio::test]
async fn moves_made_while_subscribing_are_not_lost() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let id = save_game(&shared, red, black, Duration::ZERO, Duration::from_secs(60), &[]).await;
  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
  let (mut session, mut rx) = connected_session(&shared, &state);

  let gate = shared.db.players_gate.clone().lock_owned().await;
  let mut subscription = Box::pin(session.subscribe(&state, GameId(id)));
  assert!((&mut subscription).now_or_never().is_none());
  put_point(&shared, &state, id, red, 0).await;
  drop(gate);
  subscription.await.unwrap();

  // Clients ignore moves that come before the game itself.
  let mut moves = None;
  while let Some(Some(response)) = rx.next().now_or_never() {
    match response {
      message::Response::GameInit { moves: sent, .. } => moves = Some(sent),
      message::Response::PutPoint { _move, .. } => {
        if let Some(moves) = moves.as_mut() {
          moves.push(_move);
        }
      }
      _ => {}
    }
  }
  let last = moves.unwrap().pop().unwrap();
  assert_eq!((last.coordinate.x, last.coordinate.y, last.player), (0, 0, Player::Red));
}

async fn replayed_clocks(shared: &SessionShared, id: Uuid) -> (f64, f64) {
  let game = shared.db.get_game(id).await.unwrap();
  let (red_time, black_time, _) = replay_clocks(&game.game, &game.moves);
  (red_time.as_secs_f64(), black_time.as_secs_f64())
}

fn assert_clocks(actual: (f64, f64), expected: (f64, f64)) {
  assert!(
    (actual.0 - expected.0).abs() < 1.0 && (actual.1 - expected.1).abs() < 1.0,
    "{actual:?} != {expected:?}"
  );
}

#[tokio::test]
async fn system_time_jumps_do_not_change_clocks() {
  // The system time jumps by an hour in either direction after the last move.
  let hour = Duration::from_secs(60 * 60);
  for jump_forward in [true, false] {
    let shared = shared();
    let state = Arc::new(State::default());
    let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
    let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
    let minute = Duration::from_secs(60);
    // The saved time is what the system time was before the jump.
    let id = save_game(&shared, red, black, Duration::ZERO, minute, &[]).await;
    restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
    let game = state.game(GameId(id)).unwrap();
    let mut game_state = game.state.lock().await;
    let timestamp = if jump_forward {
      game_state.last_move_timestamp - hour
    } else {
      game_state.last_move_timestamp + hour
    };
    game_state.last_move_timestamp = timestamp;
    // Red has been thinking for 10 seconds.
    game_state.last_move_time -= Duration::from_secs(10);
    drop(game_state);

    assert_clocks(put_point(&shared, &state, id, red, 0).await, (50.0, 60.0));
    assert_clocks(put_point(&shared, &state, id, black, 1).await, (50.0, 60.0));

    // The saved times differ by what the players were charged.
    let moves = shared.db.get_game(id).await.unwrap().moves;
    let after = |m: &db::Move| (m.timestamp - primitive(timestamp)).as_seconds_f64();
    let [.., red_move, black_move] = &moves[..] else {
      unreachable!()
    };
    assert_clocks((after(red_move), after(black_move)), (10.0, 10.0));
  }
}

#[tokio::test]
async fn downtime_is_never_charged() {
  let shared = shared();
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  // Red moved in 10 seconds, then the server was down for 20.
  let id = save_game(
    &shared,
    red,
    black,
    Duration::from_secs(30),
    Duration::from_secs(60),
    &[(0, 0, 10_000)],
  )
  .await;

  // Neither right after the restart, nor after one more.
  for (player, x) in [(black, 1), (red, 2)] {
    let state = Arc::new(State::default());
    restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
    let clocks = put_point(&shared, &state, id, player, x).await;
    assert_clocks(clocks, (50.0, 60.0));
    assert_clocks(replayed_clocks(&shared, id).await, clocks);
  }
}

#[tokio::test]
async fn provider_metadata_is_cached_for_a_while() {
  use std::sync::atomic::{AtomicUsize, Ordering};
  use tokio::io::{AsyncReadExt, AsyncWriteExt};

  // An OIDC provider that counts discoveries.
  let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
  let issuer = format!("http://{}", listener.local_addr().unwrap());
  let shared = shared_with_issuer(issuer.clone());
  let discoveries = Arc::new(AtomicUsize::new(0));
  let counter = discoveries.clone();
  tokio::spawn(async move {
    loop {
      let (mut stream, _) = listener.accept().await.unwrap();
      let mut request = [0; 4096];
      let length = stream.read(&mut request).await.unwrap();
      let body = if request[..length].starts_with(b"GET /jwks") {
        r#"{"keys":[]}"#.to_string()
      } else {
        counter.fetch_add(1, Ordering::SeqCst);
        serde_json::json!({
          "issuer": issuer,
          "authorization_endpoint": format!("{issuer}/auth"),
          "jwks_uri": format!("{issuer}/jwks"),
          "response_types_supported": ["code"],
          "subject_types_supported": ["public"],
          "id_token_signing_alg_values_supported": ["RS256"],
        })
        .to_string()
      };
      let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
      );
      stream.write_all(response.as_bytes()).await.unwrap();
    }
  });
  let discoveries = || discoveries.load(Ordering::SeqCst);

  shared.provider_metadata(false).await.unwrap();
  shared.provider_metadata(false).await.unwrap();
  assert_eq!(discoveries(), 1);

  shared.provider_metadata(true).await.unwrap();
  shared.provider_metadata(false).await.unwrap();
  assert_eq!(discoveries(), 2);

  shared.provider_metadata.lock().unwrap().as_mut().unwrap().0 -= PROVIDER_METADATA_TTL;
  shared.provider_metadata(false).await.unwrap();
  shared.provider_metadata(false).await.unwrap();
  assert_eq!(discoveries(), 3);
}

#[tokio::test]
async fn draw_offer_is_valid_until_the_next_move() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let minute = Duration::from_secs(60);
  let id = save_game(&shared, red, black, Duration::ZERO, minute, &[]).await;
  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
  let pending = async |state: &State| {
    let game = state.game(GameId(id)).unwrap();
    game.state.lock().await.draw_offer
  };
  let draw = async |player| {
    let mut session = Session::new(shared.clone(), make_rng::<StdRng>());
    session.player_id = Some(PlayerId(player));
    session.draw(&state, GameId(id)).await.unwrap();
  };
  let restored = async || {
    let state = Arc::new(State::default());
    restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
    pending(&state).await
  };

  draw(red).await;
  assert_eq!(pending(&state).await, Some(Player::Red));
  assert_eq!(restored().await, Some(Player::Red));

  put_point(&shared, &state, id, red, 0).await;
  assert_eq!(pending(&state).await, None);
  assert_eq!(restored().await, None);

  // This is a new offer rather than an agreement to the old one.
  draw(black).await;
  assert_eq!(pending(&state).await, Some(Player::Black));
  assert_eq!(restored().await, Some(Player::Black));
}

#[test]
fn time_control_is_fischer_by_default() {
  let parse = |json| serde_json::from_str::<message::GameTime>(json).unwrap().control;
  assert_eq!(parse(r#"{"total":60,"increment":5}"#), message::TimeControl::Fischer);
  assert_eq!(
    parse(r#"{"total":60,"increment":5,"control":"Delay"}"#),
    message::TimeControl::Delay
  );
}

#[test]
fn clocks_follow_the_time_control() {
  let secs = Duration::from_secs;
  let fischer = GameTime {
    total: secs(60),
    increment: secs(10),
    control: message::TimeControl::Fischer,
  };
  let delay = GameTime {
    control: message::TimeControl::Delay,
    ..fischer.clone()
  };

  // A move within the delay is free, but what's left of the delay is lost.
  assert_eq!(fischer.complete_move(secs(60), secs(4)), secs(66));
  assert_eq!(delay.complete_move(secs(60), secs(4)), secs(60));
  assert_eq!(fischer.complete_move(secs(60), secs(25)), secs(45));
  assert_eq!(delay.complete_move(secs(60), secs(25)), secs(45));

  let left = |time: &GameTime, elapsed| {
    let left = time.time_left(secs(60), secs(50), Player::Black, secs(elapsed));
    (left.red.as_secs(), left.black.as_secs(), left.delay.as_secs())
  };
  assert_eq!(left(&fischer, 4), (60, 46, 0));
  assert_eq!(left(&delay, 4), (60, 50, 6));
  assert_eq!(left(&delay, 25), (60, 35, 0));
  assert_eq!(left(&delay, 100), (60, 0, 0));
}

#[tokio::test]
async fn delay_is_not_charged() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let time = GameTime {
    total: Duration::from_secs(60),
    increment: Duration::from_secs(10),
    control: message::TimeControl::Delay,
  };
  let id = save_game_with_time(&shared, red, black, Duration::ZERO, time, &[]).await;
  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();
  let game = state.game(GameId(id)).unwrap();
  let think = async |secs| game.state.lock().await.last_move_time -= Duration::from_secs(secs);

  think(5).await;
  assert_clocks(put_point(&shared, &state, id, red, 0).await, (60.0, 60.0));
  think(30).await;
  assert_clocks(put_point(&shared, &state, id, black, 1).await, (60.0, 40.0));
  // More than the clock has, but not together with the delay.
  think(65).await;
  let clocks = put_point(&shared, &state, id, red, 2).await;
  assert_clocks(clocks, (5.0, 40.0));
  assert_clocks(replayed_clocks(&shared, id).await, clocks);
}

#[tokio::test]
async fn game_with_delay_times_out_after_the_delay() {
  let shared = shared();
  let state = Arc::new(State::default());
  let red = shared.db.create_bot("red".to_string(), vec![1]).await.unwrap().id;
  let black = shared.db.create_bot("black".to_string(), vec![2]).await.unwrap().id;
  let time = GameTime {
    total: Duration::from_millis(200),
    increment: Duration::from_millis(800),
    control: message::TimeControl::Delay,
  };
  let id = save_game_with_time(&shared, red, black, Duration::ZERO, time, &[]).await;
  restore_games(&state, &shared, &mut make_rng::<StdRng>()).await.unwrap();

  // The timer is set again by the move.
  for player in [red, black] {
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(state.game(GameId(id)).is_some());
    if player == red {
      put_point(&shared, &state, id, red, 0).await;
    }
  }
  tokio::time::sleep(Duration::from_millis(1000)).await;
  assert!(state.game(GameId(id)).is_none());
  assert_eq!(
    shared.db.get_game(id).await.unwrap().game.result,
    Some(db::GameResult::TimeOutBlack)
  );
}

#[tokio::test]
async fn creator_plays_the_chosen_color() {
  let shared = shared();
  let state = Arc::new(State::default());
  let creator = PlayerId(shared.db.create_bot("creator".to_string(), vec![1]).await.unwrap().id);
  let joiner = PlayerId(shared.db.create_bot("joiner".to_string(), vec![2]).await.unwrap().id);
  let session = |player_id| {
    let mut session = Session::new(shared.clone(), make_rng::<StdRng>());
    session.player_id = Some(player_id);
    session
  };

  // Clients that don't choose move first.
  for (color, red, black) in [
    ("", creator, joiner),
    (r#","color":"Red""#, creator, joiner),
    (r#","color":"Black""#, joiner, creator),
  ] {
    let request = format!(
      r#"{{"command":"Create","config":{{"size":{{"width":16,"height":16}},"time":{{"total":60,"increment":5}},"opening":"Cross"}}{color}}}"#
    );
    let message::Request::Create {
      config,
      opponent,
      color,
      position,
    } = serde_json::from_str(&request).unwrap()
    else {
      unreachable!()
    };
    session(creator)
      .create(&state, config, opponent, color, position)
      .await
      .unwrap();
    let game_id = state.with(|state| *state.open_games.keys().next().unwrap());
    session(joiner).join(&state, game_id).await.unwrap();

    let game = state.game(game_id).unwrap();
    assert_eq!((game.red_player_id, game.black_player_id), (red, black));
    let saved = shared.db.get_game(game_id.0).await.unwrap().game;
    assert_eq!((saved.red_player_id, saved.black_player_id), (red.0, black.0));
  }
}

fn custom_config() -> message::GameConfig {
  message::GameConfig {
    size: message::FieldSize { width: 16, height: 16 },
    time: message::GameTime {
      total: Duration::from_secs(60),
      increment: Duration::from_secs(5),
      control: message::TimeControl::Fischer,
    },
    opening: message::Opening::Custom,
  }
}

fn position(moves: &[(u32, u32, Player)]) -> Vec<message::Move> {
  moves
    .iter()
    .map(|&(x, y, player)| message::Move {
      coordinate: message::Coordinate { x, y },
      player,
    })
    .collect()
}

#[tokio::test]
async fn game_starts_from_a_custom_position() {
  use Player::{Black, Red};

  // Black surrounds a red point, not in turns, and it's black's turn.
  let moves = position(&[
    (5, 5, Red),
    (4, 5, Black),
    (6, 5, Black),
    (5, 4, Black),
    (5, 6, Black),
    (8, 8, Red),
  ]);
  for (moves, turn, score) in [(moves, Black, 1), (Vec::new(), Red, 0)] {
    let shared = shared();
    let state = Arc::new(State::default());
    let (mut creator, _creator_rx) = connected_session(&shared, &state);
    let (mut joiner, mut rx) = connected_session(&shared, &state);
    let creator_id = shared.db.create_bot("creator".to_string(), vec![1]).await.unwrap().id;
    let joiner_id = shared.db.create_bot("joiner".to_string(), vec![2]).await.unwrap().id;
    creator.player_id = Some(PlayerId(creator_id));
    joiner.player_id = Some(PlayerId(joiner_id));

    creator
      .create(&state, custom_config(), None, Red, Some(moves.clone()))
      .await
      .unwrap();
    let game_id = state.with(|state| *state.open_games.keys().next().unwrap());
    joiner.join(&state, game_id).await.unwrap();
    while rx.next().now_or_never().is_some() {}

    joiner.subscribe(&state, game_id).await.unwrap();
    let message::Response::GameInit { game, moves: sent, .. } = next(&mut rx) else {
      panic!("the game must be sent after subscribing");
    };
    assert_eq!(game.config, custom_config());
    assert_eq!(sent, moves);

    let game = state.game(game_id).unwrap();
    {
      let game_state = game.state.lock().await;
      assert_eq!(game_state.turn(), turn);
      assert_eq!(game_state.field.captured_count(Black), score);
    }

    // Only the move of the game changes the clocks, also when they are replayed
    // from the db.
    let player = if turn == Red { &creator } else { &joiner };
    player
      .put_point(&state, game_id, message::Coordinate { x: 0, y: 0 })
      .await
      .unwrap();
    let saved = shared.db.get_game(game_id.0).await.unwrap();
    assert_eq!(saved.game.opening_moves_count as usize, moves.len());
    assert_eq!(saved.moves.len(), moves.len() + 1);
    let (red_time, black_time, _) = replay_clocks(&saved.game, &saved.moves);
    let game_state = game.state.lock().await;
    assert_clocks(
      (red_time.as_secs_f64(), black_time.as_secs_f64()),
      (game_state.red_time.as_secs_f64(), game_state.black_time.as_secs_f64()),
    );
    let waiting = if turn == Red { black_time } else { red_time };
    assert_eq!(waiting, Duration::from_secs(60));
  }
}

fn cross_config(size: u32) -> message::GameConfig {
  message::GameConfig {
    size: message::FieldSize {
      width: size,
      height: size,
    },
    opening: message::Opening::Cross,
    ..custom_config()
  }
}

/// A bot named "creator" and `joiners` people.
async fn bot_and_joiners(shared: &Arc<SessionShared>, joiners: u8) -> (Session<StdRng>, Vec<Session<StdRng>>) {
  let session = |id| {
    let mut session = Session::new(shared.clone(), make_rng::<StdRng>());
    session.player_id = Some(PlayerId(id));
    session
  };
  let mut bot = session(shared.db.create_bot("creator".to_string(), vec![0]).await.unwrap().id);
  bot.is_bot = true;
  let mut sessions = Vec::new();
  for i in 1..=joiners {
    sessions.push(session(
      shared.db.create_bot(format!("joiner{i}"), vec![i]).await.unwrap().id,
    ));
  }
  (bot, sessions)
}

#[tokio::test]
async fn joining_a_game_of_a_bot_closes_its_other_games() {
  let shared = shared();
  let state = Arc::new(State::default());
  let (mut bot, mut joiners) = bot_and_joiners(&shared, 2).await;
  let (_watcher, mut rx) = connected_session(&shared, &state);

  // Somebody else's game must stay.
  joiners[1]
    .create(&state, cross_config(16), None, Player::Red, None)
    .await
    .unwrap();
  let other = state.with(|state| *state.open_games.keys().next().unwrap());
  for size in [20, 24, 30] {
    bot
      .create(&state, cross_config(size), None, Player::Red, None)
      .await
      .unwrap();
  }
  while rx.next().now_or_never().is_some() {}

  let mut games = state.with(|state| state.open_games_of(bot.player_id.unwrap()));
  assert_eq!(games.len(), 3);
  let joined = games.pop().unwrap();
  joiners[0].join(&state, joined).await.unwrap();

  assert_eq!(
    state.with(|state| state.open_games.keys().copied().collect::<Vec<_>>()),
    [other]
  );
  assert_eq!(
    state.with(|state| state.games.keys().copied().collect::<Vec<_>>()),
    [joined]
  );
  // The bot must know that it plays before its games are closed.
  assert!(matches!(next(&mut rx), message::Response::Start { game_id, .. } if game_id == joined));
  for _ in 0..2 {
    let message::Response::Close { game_id } = next(&mut rx) else {
      panic!("the other games must be closed");
    };
    games.retain(|&id| id != game_id);
  }
  assert!(games.is_empty());

  // A request sent before the bot got to know about the game.
  bot
    .create(&state, cross_config(20), None, Player::Red, None)
    .await
    .unwrap();
  assert_eq!(state.with(|state| state.open_games.len()), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn bot_plays_one_game_when_several_are_joined_at_once() {
  const GAMES: u8 = 8;

  for _ in 0..50 {
    let shared = shared();
    let state = Arc::new(State::default());
    let (mut bot, joiners) = bot_and_joiners(&shared, GAMES).await;
    for _ in 0..GAMES {
      bot
        .create(&state, cross_config(16), None, Player::Red, None)
        .await
        .unwrap();
    }
    let games = state.with(|state| state.open_games_of(bot.player_id.unwrap()));
    let joins = joiners.into_iter().zip(games).map(|(mut joiner, game_id)| {
      let state = state.clone();
      tokio::spawn(async move { joiner.join(&state, game_id).await })
    });
    for join in futures::future::join_all(joins).await {
      join.unwrap().unwrap();
    }
    assert_eq!(state.with(|state| state.games.len()), 1);
    assert!(state.with(|state| state.open_games.is_empty()));
  }
}

#[tokio::test]
async fn number_of_open_games_is_limited() {
  let shared = shared();
  let state = Arc::new(State::default());
  let (bot, mut joiners) = bot_and_joiners(&shared, 1).await;
  for (mut session, limit) in [(bot, MAX_BOT_OPEN_GAMES), (joiners.pop().unwrap(), 1)] {
    for i in 0..=limit {
      let result = session.create(&state, cross_config(16), None, Player::Red, None).await;
      assert_eq!(result.is_ok(), i < limit);
    }
    assert_eq!(
      state
        .with(|state| state.open_games_of(session.player_id.unwrap()))
        .len(),
      limit
    );
  }
}

#[tokio::test]
async fn invalid_custom_positions_are_rejected() {
  use Player::{Black, Red};

  let shared = shared();
  let state = State::default();
  let mut session = Session::new(shared.clone(), make_rng::<StdRng>());
  session.player_id = Some(PlayerId(
    shared.db.create_bot("creator".to_string(), vec![1]).await.unwrap().id,
  ));
  let cross = message::GameConfig {
    opening: message::Opening::Cross,
    ..custom_config()
  };

  for (config, position) in [
    (custom_config(), None),
    (cross, Some(Vec::new())),
    // Outside of the field.
    (custom_config(), Some(position(&[(16, 0, Red)]))),
    (custom_config(), Some(position(&[(0, 16, Red)]))),
    (custom_config(), Some(position(&[(u32::MAX, u32::MAX, Red)]))),
    // Occupied.
    (custom_config(), Some(position(&[(5, 5, Red), (5, 5, Black)]))),
    // Everything is grounded, so the game is over.
    (custom_config(), Some(position(&[(0, 0, Red), (15, 15, Black)]))),
  ] {
    let result = session.create(&state, config, None, Red, position.clone()).await;
    assert!(result.is_err(), "{position:?} must be rejected");
    assert!(state.with(|state| state.open_games.is_empty()));
  }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn simultaneous_connections_do_not_block_each_other() {
  let shared = shared();
  let state = Arc::new(State::default());
  let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
  let address = listener.local_addr().unwrap();

  const CLIENTS: usize = 20;
  for i in 0..CLIENTS {
    let token = format!("token{i}");
    shared
      .db
      .create_bot(format!("bot{i}"), hash_bot_token(&token))
      .await
      .unwrap();
  }
  let serve = tokio::spawn({
    let state = state.clone();
    async move {
      loop {
        let session = Session::new(shared.clone(), make_rng::<StdRng>());
        tokio::spawn(session.accept_connection(state.clone(), listener.accept().await.unwrap().0));
      }
    }
  });

  for round in 0..50 {
    let connections = (0..CLIENTS).map(|i| async move {
      let mut request = format!("ws://{address}").into_client_request().unwrap();
      let token = format!("Bearer token{i}").parse().unwrap();
      request.headers_mut().insert("Authorization", token);
      let (mut client, _) = tokio_tungstenite::connect_async(request).await.unwrap();
      while let Some(Ok(message)) = client.next().await {
        if let Message::Text(text) = message
          && text.contains(r#""command":"Init""#)
        {
          return client;
        }
      }
      panic!("no init message");
    });
    let clients = tokio::time::timeout(Duration::from_secs(5), futures::future::join_all(connections)).await;
    assert!(clients.is_ok(), "connections are blocked in round {round}");
  }
  serve.abort();
}

#[tokio::test]
async fn connecting_client_does_not_hold_up_others() {
  let shared = shared();
  let state = Arc::new(State::default());
  let (_other, mut rx) = connected_session(&shared, &state);
  let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
  let url = format!("ws://{}", listener.local_addr().unwrap());

  let gate = shared.db.players_gate.clone().lock_owned().await;
  let (client, accepted) = tokio::join!(
    tokio_tungstenite::connect_async(url),
    listener.accept().map(|accepted| {
      let session = Session::new(shared.clone(), make_rng::<StdRng>());
      tokio::spawn(session.accept_connection(state.clone(), accepted.unwrap().0))
    }),
  );
  let (mut client, _) = client.unwrap();
  while state.with(|state| state.connections.len()) < 2 {
    tokio::task::yield_now().await;
  }

  // The new client is still waiting for the db.
  let closed = message::Response::Close {
    game_id: GameId(Uuid::nil()),
  };
  state.send_to_all(closed.clone());
  assert_eq!(next(&mut rx), closed);

  drop(gate);
  for command in ["Init", "Close"] {
    let Some(Ok(Message::Text(text))) = client.next().await else {
      panic!("{command} must be sent");
    };
    assert!(text.contains(&format!(r#""command":"{command}""#)), "{text}");
  }
  drop(client);
  let _ = accepted.await.unwrap();
}

#[tokio::test]
async fn player_leaves_with_the_last_connection() {
  let shared = shared();
  let state = State::default();
  let (_other, mut rx) = connected_session(&shared, &state);
  let player_id = PlayerId(Uuid::from_u128(1));
  let sessions = [(); 2].map(|_| connected_session(&shared, &state));
  for (session, _) in &sessions {
    state.with(|state| state.sign_in(session.connection_id, player_id));
  }

  state.with(|state| state.sign_out(sessions[0].0.connection_id));
  assert!(rx.next().now_or_never().is_none());
  assert!(state.with(|state| state.online_players().contains(&player_id)));
  state.with(|state| state.disconnect(sessions[1].0.connection_id));
  assert_eq!(next(&mut rx), message::Response::PlayerLeft { player_id });
  // It's not signed in anymore.
  state.with(|state| state.disconnect(sessions[0].0.connection_id));
  assert!(rx.next().now_or_never().is_none());
}

#[tokio::test]
async fn slow_client_is_disconnected_without_affecting_others() {
  let shared = shared();
  let state = State::default();
  let (_slow, mut slow_rx) = connected_session(&shared, &state);
  let (_other, mut rx) = connected_session(&shared, &state);

  for _ in 0..CONNECTION_BUFFER * 2 {
    state.send_to_all(message::Response::Ping);
    assert_eq!(next(&mut rx), message::Response::Ping);
  }
  // What was queued is still sent, and then the queue ends.
  let mut received = 0;
  while let Some(Some(_)) = slow_rx.next().now_or_never() {
    received += 1;
  }
  assert!((CONNECTION_BUFFER..CONNECTION_BUFFER * 2).contains(&received));
  assert!(matches!(slow_rx.next().now_or_never(), Some(None)));
}

#[test]
fn panic_does_not_break_the_state() {
  let state = State::default();
  let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| state.with(|_| panic!("expected"))));
  assert!(panicked.is_err());
  assert!(state.with(|state| state.games.is_empty()));
}

fn oidc_player(subject: &str) -> db::OidcPlayer {
  db::OidcPlayer {
    subject: subject.to_string(),
    email: Some(format!("{subject}@example.invalid")),
    email_verified: Some(true),
    name: None,
    nickname: None,
    preferred_username: None,
  }
}

/// A session with a connection which responses can be read from.
fn connected_session(shared: &Arc<SessionShared>, state: &State) -> (Session<StdRng>, Receiver<message::Response>) {
  let session = Session::new(shared.clone(), make_rng::<StdRng>());
  let (tx, rx) = mpsc::channel(CONNECTION_BUFFER);
  state.with(|state| {
    state
      .connections
      .insert(session.connection_id, Connection::new(tx, None))
  });
  (session, rx)
}

fn next(rx: &mut Receiver<message::Response>) -> message::Response {
  rx.next().now_or_never().flatten().expect("a response must be sent")
}

async fn registration(session: &Session<StdRng>, state: &State, rx: &mut Receiver<message::Response>) -> String {
  session.ask_registration(state, oidc_player("subject"), true).unwrap();
  let message::Response::ChooseNickname {
    registration: Some(registration),
    suggestion: None,
  } = next(rx)
  else {
    panic!("a new player must be asked for a nickname");
  };
  registration
}

#[test]
fn generated_nicknames_are_recognized() {
  for nickname in ["player_a1B2", "player_a1B2_2", "player_a1B2_15"] {
    assert!(db::is_generated_nickname(nickname), "{nickname}");
  }
  for nickname in [
    "player",
    "player_",
    "player_a1B",
    "player_a1B2c",
    "player_a1B2_",
    "player_a1B2_x",
    "a1B2",
  ] {
    assert!(!db::is_generated_nickname(nickname), "{nickname}");
  }
}

#[test]
fn suggested_nickname_never_comes_from_email() {
  let mut player = oidc_player("subject");
  assert_eq!(player.suggested_nickname(), None);
  player.name = Some("John Doe".to_string());
  assert_eq!(player.suggested_nickname(), Some("John_Doe".to_string()));
}

#[tokio::test]
async fn new_player_is_created_with_the_chosen_nickname() {
  let shared = shared();
  let state = State::default();
  shared.db.create_bot("Taken".to_string(), vec![1]).await.unwrap();
  let (mut session, mut rx) = connected_session(&shared, &state);
  let registration = registration(&session, &state, &mut rx).await;

  // Nothing is saved until an available nickname is chosen.
  for nickname in ["taken", "a", "with space", "player_a1B2"] {
    session
      .choose_nickname(&state, nickname.to_string(), Some(registration.clone()))
      .await
      .unwrap();
    assert_eq!(
      next(&mut rx),
      message::Response::NicknameAvailable {
        nickname: nickname.to_string(),
        available: false
      }
    );
  }
  assert_eq!(session.player_id, None);
  assert_eq!(shared.db.find_player(&oidc_player("subject")).await.unwrap(), None);

  session
    .choose_nickname(&state, "chosen".to_string(), Some(registration.clone()))
    .await
    .unwrap();
  let player = shared.db.find_player(&oidc_player("subject")).await.unwrap().unwrap();
  assert_eq!(player.nickname, "chosen");
  assert_eq!(session.player_id, Some(PlayerId(player.id)));
  assert!(matches!(next(&mut rx), message::Response::PlayerJoined { .. }));
  assert!(matches!(next(&mut rx), message::Response::Auth { .. }));
  assert!(rx.next().now_or_never().is_none());

  // Choosing in another tab signs in as the same player.
  let (mut other, _rx) = connected_session(&shared, &state);
  other
    .choose_nickname(&state, "another".to_string(), Some(registration))
    .await
    .unwrap();
  assert_eq!(other.player_id, session.player_id);
  assert_eq!(shared.db.get_player(player.id).await.unwrap().nickname, "chosen");
}

#[tokio::test]
async fn invalid_registration_is_rejected() {
  let shared = shared();
  let state = State::default();
  let (mut session, mut rx) = connected_session(&shared, &state);

  let mut jar = CookieJar::new();
  jar.private_mut(&shared.cookie_key).add(Cookie::new(
    "kropki_registration",
    serde_json::to_string(&RegistrationCookie {
      oidc_player: oidc_player("subject"),
      remember_me: true,
      expires_at: SystemTime::now() - Duration::from_secs(1),
    })
    .unwrap(),
  ));
  let expired = jar.get("kropki_registration").unwrap().value().to_string();

  for registration in [expired, "forged".to_string()] {
    session
      .choose_nickname(&state, "chosen".to_string(), Some(registration))
      .await
      .unwrap();
    assert_eq!(next(&mut rx), message::Response::RegistrationExpired);
  }
  assert_eq!(session.player_id, None);
}

#[tokio::test]
async fn generated_nickname_is_replaced_once() {
  let shared = shared();
  let state = State::default();
  let player = shared
    .db
    .create_player(&oidc_player("subject"), "player_a1B2")
    .await
    .unwrap()
    .unwrap();
  let (mut session, mut rx) = connected_session(&shared, &state);

  // Signing in works as usual, but the player is asked for a nickname.
  session.sign_in(&state, player.clone(), true).unwrap();
  assert!(matches!(next(&mut rx), message::Response::PlayerJoined { .. }));
  assert!(matches!(next(&mut rx), message::Response::Auth { .. }));
  let ask = message::Response::ChooseNickname {
    registration: None,
    suggestion: None,
  };
  assert_eq!(next(&mut rx), ask);

  // So is a player who was signed in before.
  let mut restored = Session::new(shared.clone(), make_rng::<StdRng>());
  restored.player_id = Some(PlayerId(player.id));
  let (tx, mut restored_rx) = mpsc::channel(CONNECTION_BUFFER);
  let (init_tx, init_rx) = oneshot::channel();
  restored.init(&state, tx, init_tx).await.unwrap();
  assert!(matches!(init_rx.await.unwrap(), message::Response::Init { .. }));
  assert_eq!(next(&mut restored_rx), ask);
  assert!(matches!(next(&mut rx), message::Response::PlayerJoined { .. }));

  session
    .choose_nickname(&state, "chosen".to_string(), None)
    .await
    .unwrap();
  for rx in [&mut rx, &mut restored_rx] {
    let message::Response::NicknameChanged { player_id, player } = next(rx) else {
      panic!("everyone must know the new nickname");
    };
    assert_eq!(player_id, session.player_id.unwrap());
    assert_eq!(player.nickname, "chosen");
  }

  // The chosen nickname is permanent.
  session
    .choose_nickname(&state, "another".to_string(), None)
    .await
    .unwrap();
  assert!(rx.next().now_or_never().is_none());
  assert_eq!(shared.db.get_player(player.id).await.unwrap().nickname, "chosen");
}

async fn profile(
  shared: &Arc<SessionShared>,
  player_id: Uuid,
  page: u32,
) -> (Option<message::Player>, u32, u32, Vec<message::PlayedGame>) {
  let state = State::default();
  let (session, mut rx) = connected_session(shared, &state);
  session.get_profile(&state, PlayerId(player_id), page).await.unwrap();
  let message::Response::Profile {
    player_id: sent_id,
    page: sent_page,
    player,
    games_count,
    pages_count,
    games,
  } = next(&mut rx)
  else {
    panic!("the profile must be sent");
  };
  assert_eq!((sent_id, sent_page), (PlayerId(player_id), page));
  (player, games_count, pages_count, games)
}

#[tokio::test]
async fn profile_has_pages_of_finished_games() {
  let shared = shared();
  let alice = shared.db.create_bot("alice".to_string(), vec![1]).await.unwrap().id;
  let bob = shared.db.create_bot("bob".to_string(), vec![2]).await.unwrap().id;
  let carol = shared.db.create_bot("carol".to_string(), vec![3]).await.unwrap().id;
  let minute = Duration::from_secs(60);

  // From the latest one, with alternating colors.
  let mut expected = Vec::new();
  for i in 0..PROFILE_PAGE_SIZE + 1 {
    let (red, black) = if i % 2 == 0 { (alice, bob) } else { (bob, alice) };
    let id = GameId(save_game(&shared, red, black, minute * (i + 1), minute, &[]).await);
    shared
      .save_result(id, SystemTime::now(), &RED_WINS, None)
      .await
      .unwrap();
    expected.push(id);
  }
  // Neither ongoing games nor games of others are there.
  save_game(&shared, alice, bob, Duration::ZERO, minute, &[]).await;
  let other = GameId(save_game(&shared, bob, carol, Duration::ZERO, minute, &[]).await);
  shared
    .save_result(other, SystemTime::now(), &RED_WINS, None)
    .await
    .unwrap();

  let mut sent = Vec::new();
  for page in 0..2 {
    let (player, games_count, pages_count, games) = profile(&shared, alice, page).await;
    assert_eq!(player, Some(shared.db.get_player(alice).await.unwrap().into()));
    assert_eq!((games_count, pages_count), (PROFILE_PAGE_SIZE + 1, 2));
    sent.extend(games);
  }
  assert_eq!(sent.iter().map(|game| game.game_id).collect::<Vec<_>>(), expected);
  assert_eq!(sent[0].result, RED_WINS);
  assert_eq!(sent[0].game.red_player.nickname, "alice");
  assert_eq!(sent[1].game.red_player.nickname, "bob");
  let age = SystemTime::now()
    .duration_since(SystemTime::UNIX_EPOCH + sent[1].start_time)
    .unwrap();
  assert_eq!(age.as_secs() / 60, 2);

  // Pages after the last one are empty.
  for page in [2, u32::MAX] {
    let (player, games_count, _, games) = profile(&shared, alice, page).await;
    assert!(player.is_some());
    assert_eq!((games_count, games.len()), (PROFILE_PAGE_SIZE + 1, 0));
  }
}

#[tokio::test]
async fn unknown_player_has_no_profile() {
  assert_eq!(profile(&shared(), Uuid::new_v4(), 0).await, (None, 0, 0, Vec::new()));
}
