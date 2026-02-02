"""Lyric transcription using OpenAI Whisper."""

from dataclasses import dataclass
from pathlib import Path

import whisper
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


@dataclass
class TranscriptionSegment:
    """A segment of transcribed audio with timing information."""
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    """Complete transcription result for a track."""
    track_name: str
    full_text: str
    segments: list[TranscriptionSegment]
    language: str


class LyricTranscriber:
    """Transcribes vocals to lyrics using Whisper."""

    MODELS = ["tiny", "base", "small", "medium", "large"]

    def __init__(self, model_size: str = "base"):
        """
        Initialize the transcriber.

        Args:
            model_size: Whisper model size. Options:
                - tiny: Fastest, least accurate
                - base: Good balance (default)
                - small: Better accuracy
                - medium: High accuracy
                - large: Best accuracy, slowest
        """
        if model_size not in self.MODELS:
            raise ValueError(f"Model must be one of: {self.MODELS}")

        self.model_size = model_size
        self._model = None

    @property
    def model(self):
        """Lazy-load the Whisper model."""
        if self._model is None:
            console.print(f"[cyan]Loading Whisper {self.model_size} model...[/cyan]")
            self._model = whisper.load_model(self.model_size)
        return self._model

    def transcribe_track(
        self,
        audio_path: Path,
        language: str | None = None,
    ) -> TranscriptionResult:
        """
        Transcribe a single audio track.

        Args:
            audio_path: Path to the audio file (ideally isolated vocals)
            language: Language code (e.g., 'en'). Auto-detected if None.

        Returns:
            TranscriptionResult with full text and segments
        """
        audio_path = Path(audio_path)

        options = {"task": "transcribe"}
        if language:
            options["language"] = language

        result = self.model.transcribe(str(audio_path), **options)

        segments = [
            TranscriptionSegment(
                start=seg["start"],
                end=seg["end"],
                text=seg["text"].strip(),
            )
            for seg in result["segments"]
        ]

        return TranscriptionResult(
            track_name=audio_path.stem,
            full_text=result["text"].strip(),
            segments=segments,
            language=result.get("language", "unknown"),
        )

    def transcribe_album(
        self,
        vocals_paths: dict[str, Path],
        language: str | None = None,
    ) -> dict[str, TranscriptionResult]:
        """
        Transcribe vocals for all tracks in an album.

        Args:
            vocals_paths: Dictionary mapping track names to vocal file paths
            language: Language code for all tracks. Auto-detected if None.

        Returns:
            Dictionary mapping track names to TranscriptionResults
        """
        results = {}

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            for track_name, vocals_path in vocals_paths.items():
                task = progress.add_task(
                    f"Transcribing {track_name}...",
                    total=None,
                )
                try:
                    result = self.transcribe_track(vocals_path, language)
                    results[track_name] = result
                    progress.update(
                        task,
                        description=f"[green]Done: {track_name}[/green]"
                    )
                except Exception as e:
                    progress.update(
                        task,
                        description=f"[red]Failed: {track_name}[/red]"
                    )
                    console.print(f"  Error: {e}")
                progress.remove_task(task)

        return results

    def save_lyrics(
        self,
        transcriptions: dict[str, TranscriptionResult],
        output_dir: Path,
    ) -> dict[str, Path]:
        """
        Save transcribed lyrics to text files.

        Args:
            transcriptions: Dictionary of transcription results
            output_dir: Directory to save lyrics files

        Returns:
            Dictionary mapping track names to lyrics file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {}
        for track_name, result in transcriptions.items():
            lyrics_path = output_dir / f"{track_name}_lyrics.txt"
            with open(lyrics_path, "w", encoding="utf-8") as f:
                f.write(result.full_text)
            paths[track_name] = lyrics_path

        return paths
