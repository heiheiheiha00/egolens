"""Command line for project preview, data preparation and service control."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="egolens")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check configuration without loading GPU models")
    for action in ["start", "stop", "status"]:
        command = sub.add_parser(action, help=f"{action.capitalize()} local inference services")
        command.add_argument(
            "--services",
            nargs="+",
            choices=["visual", "tracker", "web"],
            default=["tracker", "visual", "web"]
            if action != "stop"
            else ["web", "visual", "tracker"],
        )
    command = sub.add_parser("site", help="Serve only the project page, without GPU/API calls")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=18781)
    command = sub.add_parser(
        "ingest", help="Index a private video using the running visual service"
    )
    command.add_argument("video")
    command.add_argument("--day", default="DAY1", help="Recording day, e.g. DAY2")
    command.add_argument(
        "--start", default="12000000", metavar="HHMMSSFF", help="Start time on the recording clock"
    )
    command.add_argument("--title")
    command.add_argument("--segment-seconds", type=float, default=30)
    command.add_argument(
        "--transcribe",
        action="store_true",
        help="Also prepare time-aligned speech using the audio environment",
    )
    command = sub.add_parser("transcribe", help="Prepare VAD/ASR with operator-provided weights")
    command.add_argument("video")
    command.add_argument(
        "--start", default="12000000", metavar="HHMMSSFF", help="Start time on the recording clock"
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ["start", "stop", "status"]:
        from egolens.control import control

        control(args.command, args.services)
    elif args.command == "doctor":
        from egolens.control import doctor

        raise SystemExit(0 if doctor() else 1)
    elif args.command == "site":
        from egolens.site_server import serve

        serve(args.host, args.port)
    elif args.command == "ingest":
        from egolens.ingest import ingest

        ingest(args)
    elif args.command == "transcribe":
        from egolens.audio.transcribe import transcribe

        transcribe(args.video, args.start)
