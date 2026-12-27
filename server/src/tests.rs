use super::*;
use crate::db::Db;
use std::time::Duration;
use uuid::Uuid;

fn shared() -> Arc<SessionShared> {
  Arc::new(SessionShared {
    db: db::InMemoryDb::default(),
    http_client: reqwest::Client::new(),
    cookie_key: Key::generate(),
    oidc: config::OidcConfig {
      issuer_url: openidconnect::IssuerUrl::new("https://example.invalid".to_string()).unwrap(),
      client_id: openidconnect::ClientId::new("test".to_string()),
      client_secret: None,
    },
    shutdown: CancellationToken::new(),
    tasks: TaskTracker::new(),
  })
}

const RED_WINS: message::GameResult = message::GameResult::Win {
  winner: Player::Red,
  reason: message::WinReason::Resigned,
};

/// Saves a 16x16 game with a cross opening started `age` ago, with the given
/// moves after the opening, each `(x, y, milliseconds after the start)`.
async fn save_game(
  shared: &SessionShared,
  red: Uuid,
  black: Uuid,
  age: Duration,
  total: Duration,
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
  for (i, ((x, y), time)) in opening.into_iter().map(|m| (m, start)).chain(rest).enumerate() {
    db_moves.push(db::Move {
      game_id: id,
      player: player.into(),
      number: i as i16,
      x: x as i16,
      y: y as i16,
      timestamp: primitive(time),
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
        total_time_ms: total.as_millis() as i64,
        increment_ms: 0,
        opening: db::Opening::Cross,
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

  assert!(!state.games.pin().contains_key(&GameId(old)));
  let game = state.games.pin().get(&GameId(recent)).cloned().unwrap();
  let game_state = game.state.read().await;
  assert_eq!(game_state.turn(), Player::Black);
  assert_eq!(game_state.red_time, Duration::from_secs(50));
  // The downtime isn't charged.
  assert_eq!(game_state.black_time, Duration::from_secs(60));
  assert!(game_state.last_move_time.elapsed().unwrap() < Duration::from_secs(5));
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
  let game = state.games.pin().get(&GameId(id)).cloned().unwrap();
  assert_eq!(game.state.read().await.red_time, Duration::from_millis(100));

  tokio::time::sleep(Duration::from_millis(500)).await;
  assert!(!state.games.pin().contains_key(&GameId(id)));
  assert!(game.state.read().await.finished);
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
  assert!(state.connections.pin().is_empty());
}
