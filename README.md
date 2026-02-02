# Song Analyzer

Analyzes an album of audio files by separating vocals from instrumentals, transcribing lyrics, and performing comprehensive lyric analysis to surface surprising insights.

## Features

- **Audio Separation**: Uses Demucs to isolate vocals and instrumentals
- **Lyric Transcription**: Uses OpenAI Whisper (local) to transcribe vocals
- **Sentiment Analysis**: Emotional scoring per song, mood arcs, album journey
- **Linguistic Analysis**: Vocabulary richness, rhyme detection, repetition patterns
- **Thematic Analysis**: Topic modeling, keyword extraction, motif tracking
- **Reports**: Terminal output, JSON export, interactive HTML report with charts

### "Surprising" Insights Generated

- **Emotional Rollercoaster Score** - How much sentiment varies across the album
- **Vocabulary Showoff** - Song with the richest vocabulary
- **Broken Record Award** - Most repetitive song
- **Rhyme Density Champion** - Most rhymes per line
- **Mood Whiplash** - Biggest sentiment shift between consecutive tracks
- **Thematic Outlier** - Most thematically distinct song
- **Album Thesis** - AI-generated summary of central themes

## Project Structure

```
song-analyzer/
├── analyzer/
│   ├── __init__.py
│   ├── separator.py      # Demucs audio separation
│   ├── transcriber.py    # Whisper transcription
│   ├── sentiment.py      # Emotional analysis (TextBlob, VADER)
│   ├── linguistics.py    # Vocabulary, rhymes, repetition
│   ├── themes.py         # Topic modeling (LDA)
│   └── report.py         # Terminal, JSON, HTML output
├── main.py               # CLI entry point
├── requirements.txt
└── README.md
```

## Prerequisites

### Python Version

**Requires Python 3.11 or 3.12** - PyTorch does not support Python 3.13+ yet.

If you have a newer Python version installed, install Python 3.11 alongside it:
1. Download from https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
2. Run installer, check "Add python.exe to PATH"
3. Use `py -3.11` to invoke this version

### FFmpeg

**Required for audio loading**. Install on Windows:
1. Download: https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to your PATH:
   - Press `Win + R`, type `sysdm.cpl`, press Enter
   - Advanced tab → Environment Variables
   - Edit `Path` under User variables, add `C:\ffmpeg\bin`
4. Restart terminal and verify: `ffmpeg -version`

## Installation

### Step 1: Create Virtual Environment

```bash
cd C:\Users\Joe\Documents\code\song-analyzer
py -3.11 -m venv venv
venv\Scripts\activate
```

Your prompt should show `(venv)` when activated.

### Step 2: Install PyTorch

**For CPU (recommended if you have RTX 50-series or compatibility issues):**
```bash
pip install torch torchaudio
```

**For NVIDIA GPU (RTX 40-series or older):**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Note: RTX 50-series (Blackwell) GPUs are not yet supported by PyTorch stable releases.

### Step 3: Install Demucs

```bash
pip install demucs
```

### Step 4: Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

### Troubleshooting Installation

**"No matching distribution found for torch"**
- Your Python version is too new. Use Python 3.11 or 3.12.

**"lameenc" errors with demucs**
- Install PyTorch first, then `pip install demucs --no-deps`, then `pip install dora-search diffq einops julius`

**"TorchCodec" or "FFmpeg not installed" errors**
- Install FFmpeg (see Prerequisites above)
- Make sure to restart your terminal after adding to PATH

**CUDA/GPU compatibility warnings**
- Use CPU version: `pip uninstall torch torchaudio && pip install torch torchaudio`

## Usage

Activate the virtual environment first:
```bash
venv\Scripts\activate
```

### Basic Usage

```bash
python main.py "C:\path\to\album\folder"
```

### With Options

```bash
python main.py "C:\path\to\album" -o results -n "Album Name" -w small
```

### CLI Options

| Option | Description |
|--------|-------------|
| `-o, --output` | Output directory (default: ./output) |
| `-n, --album-name` | Album name for reports |
| `-w, --whisper-model` | Whisper model: tiny, base, small, medium, large (default: base) |
| `--demucs-model` | Demucs model (default: htdemucs) |
| `--skip-separation` | Skip audio separation (use with --vocals-dir) |
| `--vocals-dir` | Directory with pre-separated vocal files |
| `--skip-transcription` | Skip transcription (use with --lyrics-dir) |
| `--lyrics-dir` | Directory with existing lyrics .txt files |
| `-l, --language` | Language code for transcription (auto-detected if not set) |
| `--n-topics` | Number of topics for thematic analysis (default: 5) |

### Examples

```bash
# Analyze album with medium Whisper model for better accuracy
python main.py "C:\Music\MyAlbum" -w medium -n "My Album"

# Use pre-separated vocals (skip separation step)
python main.py "C:\Music\MyAlbum" --skip-separation --vocals-dir "C:\Music\MyAlbum\vocals"

# Use existing lyrics files (skip transcription)
python main.py "C:\Music\MyAlbum" --skip-transcription --lyrics-dir "C:\Music\MyAlbum\lyrics"
```

## Output

Results are saved to the output directory:

```
output/
├── separated/
│   └── htdemucs/
│       └── track_name/
│           ├── vocals.wav
│           └── no_vocals.wav
├── transcripts/
│   └── track_name_lyrics.txt
├── analysis.json      # Full structured data
└── report.html        # Interactive HTML report
```

## Performance Notes

- **First run** downloads Demucs (~1GB) and Whisper models
- **CPU processing**: ~5-10 minutes per song for separation
- **GPU processing**: ~1 minute per song (RTX 40-series or older)
- For testing, start with 1-2 songs before running on a full album

## Dependencies

- **demucs** - Meta's audio source separation
- **openai-whisper** - Speech recognition
- **nltk, textblob** - NLP and sentiment analysis
- **scikit-learn** - Topic modeling (LDA)
- **pronouncing** - Rhyme detection (CMU dictionary)
- **plotly** - Interactive charts
- **rich** - Terminal formatting
- **jinja2** - HTML templating
