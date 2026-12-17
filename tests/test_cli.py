"""Check dispatch without contacting model services."""

from unittest import TestCase
from unittest.mock import patch

from egolens.cli import build_parser, main
from egolens.settings import ROOT


class EntryPointTests(TestCase):
    def test_static_site(self):
        with patch("egolens.site_server.serve") as serve:
            main(["site", "--port", "0"])
            serve.assert_called_once_with("127.0.0.1", 0)
        self.assertTrue((ROOT / "site/index.html").is_file())

    def test_order_on_shutdown(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["stop"]).services, ["web", "visual", "tracker"])
        self.assertEqual(parser.parse_args(["start", "--services", "visual"]).services, ["visual"])

    def test_video_path_and_clock(self):
        args = build_parser().parse_args(
            ["ingest", "一段 视频.mp4", "--start", "09150200", "--transcribe"]
        )
        self.assertEqual(args.video, "一段 视频.mp4")
        self.assertEqual(args.start, "09150200")
        self.assertTrue(args.transcribe)
