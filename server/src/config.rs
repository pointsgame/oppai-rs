use clap::{Arg, Command, value_parser};
use cookie::Key;
use openidconnect::{ClientId, ClientSecret, IssuerUrl, RedirectUrl};
use std::net::SocketAddr;

#[derive(Clone, Debug)]
pub struct OidcConfig {
  pub issuer_url: IssuerUrl,
  pub client_id: ClientId,
  pub client_secret: Option<ClientSecret>,
  pub redirect_url: RedirectUrl,
}

#[derive(Clone, Debug)]
pub struct Config {
  pub bind_address: SocketAddr,
  pub oidc: OidcConfig,
  #[cfg(not(feature = "in-memory"))]
  pub postgres_socket: String,
  pub cookie_key: Key,
  /// Bots to create on startup. The in-memory database lives only as long as
  /// the server, so this is the only way to get bots there.
  #[cfg(feature = "in-memory")]
  pub bots: Vec<String>,
}

#[cfg(not(feature = "in-memory"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BotCommand {
  /// Create a bot account and print its token.
  Create,
  /// Revoke all tokens of a bot and print a new one.
  ResetToken,
}

#[derive(Clone, Debug)]
pub enum Action {
  Serve(Box<Config>),
  #[cfg(not(feature = "in-memory"))]
  Bot {
    postgres_socket: String,
    command: BotCommand,
    nickname: String,
  },
}

#[cfg(not(feature = "in-memory"))]
fn postgres_socket(matches: &clap::ArgMatches) -> String {
  matches
    .get_one::<String>("postgres-socket")
    .cloned()
    .unwrap_or_else(|| {
      clap::Error::raw(
        clap::error::ErrorKind::MissingRequiredArgument,
        "--postgres-socket or POSTGRES_SOCKET is required\n",
      )
      .exit()
    })
}

pub fn cli_parse() -> Action {
  let command = Command::new(clap::crate_name!())
    .version(clap::crate_version!())
    .author(clap::crate_authors!("\n"))
    .about(clap::crate_description!())
    .subcommand_negates_reqs(true)
    .arg(
      Arg::new("bind-address")
        .long("bind-address")
        .help("IP address and port to listen on")
        .num_args(1)
        .value_parser(value_parser!(SocketAddr))
        .default_value("127.0.0.1:8080")
        .env("BIND_ADDRESS"),
    )
    .arg(
      Arg::new("oidc-issuer-url")
        .long("oidc-issuer-url")
        .help("OIDC issuer URL")
        .num_args(1)
        .required(true)
        .env("OIDC_ISSUER_URL"),
    )
    .arg(
      Arg::new("oidc-client-id")
        .long("oidc-client-id")
        .help("OIDC client ID")
        .num_args(1)
        .required(true)
        .env("OIDC_CLIENT_ID"),
    )
    .arg(
      Arg::new("oidc-client-secret")
        .long("oidc-client-secret")
        .help("OIDC client secret")
        .num_args(1)
        .env("OIDC_CLIENT_SECRET"),
    )
    .arg(
      Arg::new("oidc-redirect-url")
        .long("oidc-redirect-url")
        .help("URL of the site the OIDC provider returns to, exactly as registered there")
        .num_args(1)
        .value_parser(|url: &str| RedirectUrl::new(url.to_string()))
        .default_value("https://kropki.org/")
        .env("OIDC_REDIRECT_URL"),
    )
    .arg(
      Arg::new("cookie-key")
        .long("cookie-key")
        .help("Cookie secret key")
        .num_args(1)
        .env("COOKIE_KEY"),
    );
  #[cfg(not(feature = "in-memory"))]
  let command = command
    .arg(
      Arg::new("postgres-socket")
        .long("postgres-socket")
        .help("Postgres UNIX socket")
        .num_args(1)
        // Global arguments can't be required, so it's checked after parsing.
        .global(true)
        .env("POSTGRES_SOCKET"),
    )
    .subcommand(
      Command::new("create-bot")
        .about("Create a bot account and print its token")
        .arg(Arg::new("nickname").help("Nickname of the bot").required(true)),
    )
    .subcommand(
      Command::new("reset-bot-token")
        .about("Revoke all tokens of a bot and print a new one")
        .arg(Arg::new("nickname").help("Nickname of the bot").required(true)),
    );
  #[cfg(feature = "in-memory")]
  let command = command.arg(
    Arg::new("bot")
      .long("bot")
      .help("Create a bot with this nickname on startup and log its token")
      .num_args(1)
      .action(clap::ArgAction::Append),
  );
  let matches = command.get_matches();

  #[cfg(not(feature = "in-memory"))]
  if let Some((name, sub_matches)) = matches.subcommand() {
    let command = match name {
      "create-bot" => BotCommand::Create,
      "reset-bot-token" => BotCommand::ResetToken,
      _ => unreachable!(),
    };
    let postgres_socket = postgres_socket(sub_matches);
    return Action::Bot {
      postgres_socket,
      command,
      nickname: sub_matches.get_one::<String>("nickname").cloned().unwrap(),
    };
  }

  let issuer_url = matches.get_one::<String>("oidc-issuer-url").cloned().unwrap();
  let client_id = matches.get_one::<String>("oidc-client-id").cloned().unwrap();
  let client_secret = matches.get_one::<String>("oidc-client-secret").cloned();

  let oidc = OidcConfig {
    issuer_url: IssuerUrl::new(issuer_url).expect("Invalid OIDC issuer URL"),
    client_id: ClientId::new(client_id),
    client_secret: client_secret.map(ClientSecret::new),
    redirect_url: matches.get_one::<RedirectUrl>("oidc-redirect-url").cloned().unwrap(),
  };

  let cookie_key = matches.get_one::<String>("cookie-key").map_or_else(Key::generate, |s| {
    Key::from(hex::decode(s.as_str()).unwrap().as_slice())
  });
  Action::Serve(Box::new(Config {
    bind_address: matches.get_one::<SocketAddr>("bind-address").copied().unwrap(),
    oidc,
    #[cfg(not(feature = "in-memory"))]
    postgres_socket: postgres_socket(&matches),
    cookie_key,
    #[cfg(feature = "in-memory")]
    bots: matches
      .get_many::<String>("bot")
      .map_or_else(Vec::new, |bots| bots.cloned().collect()),
  }))
}
