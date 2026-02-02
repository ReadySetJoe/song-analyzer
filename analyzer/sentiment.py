"""Sentiment and emotional analysis of lyrics."""

from dataclasses import dataclass, field

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob

from .transcriber import TranscriptionResult

# Download VADER lexicon if needed
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)


@dataclass
class SentimentScore:
    """Sentiment scores for a piece of text."""
    polarity: float  # -1 (negative) to 1 (positive)
    subjectivity: float  # 0 (objective) to 1 (subjective)
    compound: float  # VADER compound score
    positive: float
    negative: float
    neutral: float


@dataclass
class SongSentiment:
    """Complete sentiment analysis for a song."""
    track_name: str
    overall: SentimentScore
    segment_scores: list[SentimentScore] = field(default_factory=list)
    emotional_arc: list[float] = field(default_factory=list)


@dataclass
class AlbumSentiment:
    """Album-wide sentiment analysis."""
    songs: dict[str, SongSentiment]
    album_average: SentimentScore
    emotional_journey: list[tuple[str, float]]  # (track_name, score)
    mood_variance: float  # How much sentiment varies across album
    biggest_mood_shift: tuple[str, str, float] | None  # (track1, track2, shift)


class SentimentAnalyzer:
    """Analyzes emotional content and sentiment in lyrics."""

    def __init__(self):
        self.vader = SentimentIntensityAnalyzer()

    def analyze_text(self, text: str) -> SentimentScore:
        """
        Analyze sentiment of a text passage.

        Args:
            text: Text to analyze

        Returns:
            SentimentScore with multiple metrics
        """
        # TextBlob for polarity and subjectivity
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity

        # VADER for more nuanced sentiment
        vader_scores = self.vader.polarity_scores(text)

        return SentimentScore(
            polarity=polarity,
            subjectivity=subjectivity,
            compound=vader_scores["compound"],
            positive=vader_scores["pos"],
            negative=vader_scores["neg"],
            neutral=vader_scores["neu"],
        )

    def analyze_song(self, transcription: TranscriptionResult) -> SongSentiment:
        """
        Analyze sentiment of a single song.

        Args:
            transcription: TranscriptionResult with lyrics and segments

        Returns:
            SongSentiment with overall and per-segment analysis
        """
        # Overall sentiment
        overall = self.analyze_text(transcription.full_text)

        # Per-segment sentiment for emotional arc
        segment_scores = []
        emotional_arc = []

        for segment in transcription.segments:
            if segment.text.strip():
                score = self.analyze_text(segment.text)
                segment_scores.append(score)
                emotional_arc.append(score.compound)

        return SongSentiment(
            track_name=transcription.track_name,
            overall=overall,
            segment_scores=segment_scores,
            emotional_arc=emotional_arc,
        )

    def analyze_album(
        self,
        transcriptions: dict[str, TranscriptionResult],
    ) -> AlbumSentiment:
        """
        Analyze sentiment across an entire album.

        Args:
            transcriptions: Dictionary mapping track names to transcriptions

        Returns:
            AlbumSentiment with per-song and album-wide analysis
        """
        songs = {}
        journey = []

        for track_name, transcription in transcriptions.items():
            song_sentiment = self.analyze_song(transcription)
            songs[track_name] = song_sentiment
            journey.append((track_name, song_sentiment.overall.compound))

        # Calculate album average
        if songs:
            avg_polarity = sum(s.overall.polarity for s in songs.values()) / len(songs)
            avg_subjectivity = sum(s.overall.subjectivity for s in songs.values()) / len(songs)
            avg_compound = sum(s.overall.compound for s in songs.values()) / len(songs)
            avg_positive = sum(s.overall.positive for s in songs.values()) / len(songs)
            avg_negative = sum(s.overall.negative for s in songs.values()) / len(songs)
            avg_neutral = sum(s.overall.neutral for s in songs.values()) / len(songs)

            album_average = SentimentScore(
                polarity=avg_polarity,
                subjectivity=avg_subjectivity,
                compound=avg_compound,
                positive=avg_positive,
                negative=avg_negative,
                neutral=avg_neutral,
            )

            # Calculate mood variance
            compounds = [s.overall.compound for s in songs.values()]
            mood_variance = max(compounds) - min(compounds) if compounds else 0

            # Find biggest mood shift between consecutive tracks
            biggest_shift = None
            max_shift = 0
            for i in range(len(journey) - 1):
                shift = abs(journey[i + 1][1] - journey[i][1])
                if shift > max_shift:
                    max_shift = shift
                    biggest_shift = (journey[i][0], journey[i + 1][0], shift)
        else:
            album_average = SentimentScore(0, 0, 0, 0, 0, 0)
            mood_variance = 0
            biggest_shift = None

        return AlbumSentiment(
            songs=songs,
            album_average=album_average,
            emotional_journey=journey,
            mood_variance=mood_variance,
            biggest_mood_shift=biggest_shift,
        )

    def get_emotional_rollercoaster_score(self, album: AlbumSentiment) -> float:
        """
        Calculate how much the album's mood varies (0-1 scale).

        Higher scores mean more emotional variety/contrast.
        """
        if not album.songs:
            return 0.0

        # Combine variance with number of sign changes
        compounds = [s.overall.compound for s in album.songs.values()]

        # Normalize variance to 0-1
        variance_score = min(album.mood_variance / 2, 1.0)

        # Count sign changes (positive to negative or vice versa)
        sign_changes = 0
        for i in range(len(compounds) - 1):
            if (compounds[i] >= 0) != (compounds[i + 1] >= 0):
                sign_changes += 1

        sign_change_score = sign_changes / max(len(compounds) - 1, 1)

        return (variance_score + sign_change_score) / 2
