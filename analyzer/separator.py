"""Audio source separation using Demucs."""

import subprocess
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


class AudioSeparator:
    """Separates audio tracks into vocals and instrumentals using Demucs."""

    SUPPORTED_FORMATS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}

    def __init__(self, model: str = "htdemucs"):
        """
        Initialize the separator.

        Args:
            model: Demucs model to use. Options:
                - htdemucs (default, best quality)
                - htdemucs_ft (fine-tuned, slightly better)
                - mdx_extra (good alternative)
        """
        self.model = model

    def separate_track(
        self,
        audio_path: Path,
        output_dir: Path,
        two_stems: bool = True,
    ) -> dict[str, Path]:
        """
        Separate a single audio track into stems.

        Args:
            audio_path: Path to the audio file
            output_dir: Directory to save separated stems
            two_stems: If True, only separate vocals/no_vocals (faster)

        Returns:
            Dictionary mapping stem names to output paths
        """
        audio_path = Path(audio_path)
        output_dir = Path(output_dir)

        if audio_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {audio_path.suffix}. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )

        output_dir.mkdir(parents=True, exist_ok=True)

        # Build demucs command
        cmd = [
            sys.executable, "-m", "demucs",
            "--out", str(output_dir),
            "-n", self.model,
            "-d", "cpu",  # Force CPU to avoid CUDA issues
        ]

        if two_stems:
            cmd.extend(["--two-stems", "vocals"])

        cmd.append(str(audio_path))

        # Set environment to avoid torchaudio backend issues
        import os
        env = os.environ.copy()
        env["TORCHAUDIO_USE_BACKEND_DISPATCHER"] = "0"

        # Run demucs
        try:
            console.print(f"[dim]Running: {' '.join(cmd)}[/dim]")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
        except subprocess.CalledProcessError as e:
            console.print(f"[red]Demucs stderr:[/red]\n{e.stderr}")
            console.print(f"[red]Demucs stdout:[/red]\n{e.stdout}")
            raise RuntimeError(f"Failed to separate {audio_path.name}") from e

        # Find output files
        track_name = audio_path.stem
        stems_dir = output_dir / self.model / track_name

        output_paths = {}
        if two_stems:
            vocals_path = stems_dir / "vocals.wav"
            no_vocals_path = stems_dir / "no_vocals.wav"
            if vocals_path.exists():
                output_paths["vocals"] = vocals_path
            if no_vocals_path.exists():
                output_paths["instrumental"] = no_vocals_path
        else:
            for stem in ["vocals", "drums", "bass", "other"]:
                stem_path = stems_dir / f"{stem}.wav"
                if stem_path.exists():
                    output_paths[stem] = stem_path

        return output_paths

    def separate_album(
        self,
        album_dir: Path,
        output_dir: Path,
        two_stems: bool = True,
    ) -> dict[str, dict[str, Path]]:
        """
        Separate all tracks in an album directory.

        Args:
            album_dir: Directory containing audio files
            output_dir: Directory to save separated stems
            two_stems: If True, only separate vocals/no_vocals

        Returns:
            Dictionary mapping track names to their stem paths
        """
        album_dir = Path(album_dir)
        output_dir = Path(output_dir)

        # Find all audio files
        audio_files = sorted([
            f for f in album_dir.iterdir()
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_FORMATS
        ])

        if not audio_files:
            raise ValueError(f"No audio files found in {album_dir}")

        console.print(f"[cyan]Found {len(audio_files)} audio files[/cyan]")

        results = {}
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            for audio_file in audio_files:
                task = progress.add_task(
                    f"Separating {audio_file.name}...",
                    total=None,
                )
                try:
                    stems = self.separate_track(audio_file, output_dir, two_stems)
                    results[audio_file.stem] = stems
                    progress.update(task, description=f"[green]Done: {audio_file.name}[/green]")
                except Exception as e:
                    progress.update(task, description=f"[red]Failed: {audio_file.name}[/red]")
                    console.print(f"  Error: {e}")
                progress.remove_task(task)

        return results
