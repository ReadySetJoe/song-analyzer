#!/usr/bin/env python3
"""Song Analyzer - Analyze an album's audio and lyrics."""

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from analyzer import (
    AudioSeparator,
    LyricTranscriber,
    SentimentAnalyzer,
    LinguisticAnalyzer,
    ThematicAnalyzer,
    ReportGenerator,
)

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze an album's audio and lyrics for surprising insights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py /path/to/album/
  python main.py /path/to/album/ --output ./results --whisper-model medium
  python main.py /path/to/album/ --skip-separation --vocals-dir ./existing_vocals
        """,
    )

    parser.add_argument(
        "album_dir",
        type=Path,
        help="Directory containing album audio files (FLAC, WAV, MP3)",
    )

    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("./output"),
        help="Output directory for results (default: ./output)",
    )

    parser.add_argument(
        "--album-name", "-n",
        type=str,
        default=None,
        help="Album name for reports (default: directory name)",
    )

    parser.add_argument(
        "--whisper-model", "-w",
        type=str,
        choices=["tiny", "base", "small", "medium", "large"],
        default="base",
        help="Whisper model size (default: base)",
    )

    parser.add_argument(
        "--demucs-model",
        type=str,
        default="htdemucs",
        help="Demucs model for separation (default: htdemucs)",
    )

    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Skip audio separation (use with --vocals-dir)",
    )

    parser.add_argument(
        "--vocals-dir",
        type=Path,
        default=None,
        help="Directory with pre-separated vocal files",
    )

    parser.add_argument(
        "--skip-transcription",
        action="store_true",
        help="Skip transcription (use with --lyrics-dir)",
    )

    parser.add_argument(
        "--lyrics-dir",
        type=Path,
        default=None,
        help="Directory with existing lyrics text files",
    )

    parser.add_argument(
        "--language", "-l",
        type=str,
        default=None,
        help="Language code for transcription (auto-detected if not set)",
    )

    parser.add_argument(
        "--n-topics",
        type=int,
        default=5,
        help="Number of topics for thematic analysis (default: 5)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.album_dir.exists():
        console.print(f"[red]Error:[/red] Album directory not found: {args.album_dir}")
        sys.exit(1)

    if args.skip_separation and not args.vocals_dir:
        console.print("[red]Error:[/red] --skip-separation requires --vocals-dir")
        sys.exit(1)

    if args.skip_transcription and not args.lyrics_dir:
        console.print("[red]Error:[/red] --skip-transcription requires --lyrics-dir")
        sys.exit(1)

    # Set album name
    album_name = args.album_name or args.album_dir.name

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    console.print(Panel(
        f"[bold cyan]Song Analyzer[/bold cyan]\n"
        f"Album: {album_name}\n"
        f"Source: {args.album_dir}",
        expand=False,
    ))

    # Step 1: Audio Separation
    vocals_paths = {}

    if args.skip_separation:
        console.print("\n[yellow]Skipping separation, using provided vocals...[/yellow]")
        vocals_dir = Path(args.vocals_dir)
        for f in vocals_dir.iterdir():
            if f.suffix.lower() in {".wav", ".flac", ".mp3"}:
                # Extract track name (remove _vocals suffix if present)
                track_name = f.stem.replace("_vocals", "")
                vocals_paths[track_name] = f
    else:
        console.print("\n[bold]Step 1: Separating audio tracks...[/bold]")
        separator = AudioSeparator(model=args.demucs_model)
        separated_dir = args.output / "separated"

        results = separator.separate_album(args.album_dir, separated_dir)

        for track_name, stems in results.items():
            if "vocals" in stems:
                vocals_paths[track_name] = stems["vocals"]

        console.print(f"[green]Separated {len(vocals_paths)} tracks[/green]")

    # Step 2: Transcription
    from analyzer.transcriber import TranscriptionResult

    transcriptions: dict[str, TranscriptionResult] = {}

    if args.skip_transcription:
        console.print("\n[yellow]Skipping transcription, using provided lyrics...[/yellow]")
        lyrics_dir = Path(args.lyrics_dir)
        for f in lyrics_dir.iterdir():
            if f.suffix.lower() == ".txt":
                track_name = f.stem.replace("_lyrics", "")
                with open(f, "r", encoding="utf-8") as lf:
                    text = lf.read()
                transcriptions[track_name] = TranscriptionResult(
                    track_name=track_name,
                    full_text=text,
                    segments=[],
                    language="unknown",
                )
    else:
        console.print("\n[bold]Step 2: Transcribing lyrics...[/bold]")
        transcriber = LyricTranscriber(model_size=args.whisper_model)

        transcriptions = transcriber.transcribe_album(vocals_paths, language=args.language)

        # Save lyrics
        lyrics_dir = args.output / "transcripts"
        transcriber.save_lyrics(transcriptions, lyrics_dir)
        console.print(f"[green]Transcribed {len(transcriptions)} tracks[/green]")

    if not transcriptions:
        console.print("[red]Error:[/red] No lyrics to analyze")
        sys.exit(1)

    # Step 3: Analysis
    console.print("\n[bold]Step 3: Analyzing lyrics...[/bold]")

    # Sentiment analysis
    console.print("  Analyzing sentiment...")
    sentiment_analyzer = SentimentAnalyzer()
    album_sentiment = sentiment_analyzer.analyze_album(transcriptions)

    # Linguistic analysis
    console.print("  Analyzing vocabulary and rhymes...")
    linguistic_analyzer = LinguisticAnalyzer()
    album_linguistics = linguistic_analyzer.analyze_album(transcriptions)

    # Thematic analysis
    console.print("  Discovering themes...")
    thematic_analyzer = ThematicAnalyzer(n_topics=args.n_topics)
    album_themes = thematic_analyzer.analyze_album(transcriptions)

    console.print("[green]Analysis complete![/green]")

    # Step 4: Generate Reports
    console.print("\n[bold]Step 4: Generating reports...[/bold]")

    report_gen = ReportGenerator(
        sentiment=album_sentiment,
        linguistics=album_linguistics,
        themes=album_themes,
        album_name=album_name,
    )

    # Terminal report
    report_gen.print_terminal_report()

    # JSON export
    json_path = report_gen.export_json(args.output / "analysis.json")
    console.print(f"[green]JSON saved:[/green] {json_path}")

    # HTML report
    html_path = report_gen.generate_html_report(args.output / "report.html")
    console.print(f"[green]HTML report saved:[/green] {html_path}")

    console.print("\n[bold green]Done![/bold green]")
    console.print(f"Open the HTML report: [cyan]{html_path}[/cyan]")


if __name__ == "__main__":
    main()
