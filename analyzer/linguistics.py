"""Linguistic analysis of lyrics - vocabulary, rhymes, patterns."""

import re
import string
from collections import Counter
from dataclasses import dataclass, field

import nltk
import pronouncing

from .transcriber import TranscriptionResult

# Download required NLTK data
for resource in ["punkt", "averaged_perceptron_tagger", "stopwords", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


@dataclass
class VocabularyStats:
    """Vocabulary statistics for a text."""
    total_words: int
    unique_words: int
    type_token_ratio: float  # Vocabulary richness
    hapax_legomena: list[str]  # Words used only once
    most_common: list[tuple[str, int]]
    avg_word_length: float
    long_words: list[str]  # Words with 10+ characters


@dataclass
class RhymeAnalysis:
    """Rhyme analysis results."""
    rhyme_pairs: list[tuple[str, str]]
    rhyme_density: float  # Rhymes per line
    end_rhymes: list[tuple[str, str]]
    internal_rhymes: list[tuple[str, str]]


@dataclass
class RepetitionAnalysis:
    """Analysis of repeated phrases and patterns."""
    repeated_phrases: list[tuple[str, int]]  # (phrase, count)
    most_repeated_line: tuple[str, int] | None
    repetition_ratio: float  # How repetitive (0-1)


@dataclass
class SongLinguistics:
    """Complete linguistic analysis for a song."""
    track_name: str
    vocabulary: VocabularyStats
    rhymes: RhymeAnalysis
    repetition: RepetitionAnalysis


@dataclass
class AlbumLinguistics:
    """Album-wide linguistic analysis."""
    songs: dict[str, SongLinguistics]
    album_vocabulary: VocabularyStats
    vocabulary_champion: str  # Song with highest type-token ratio
    repetition_champion: str  # Most repetitive song
    rhyme_champion: str  # Highest rhyme density
    shared_vocabulary: list[str]  # Words appearing in all songs
    unique_to_songs: dict[str, list[str]]  # Words unique to each song


class LinguisticAnalyzer:
    """Analyzes vocabulary, rhymes, and linguistic patterns in lyrics."""

    def __init__(self):
        self.stopwords = set(nltk.corpus.stopwords.words("english"))

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into words, lowercased and cleaned."""
        # Remove punctuation and lowercase
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        words = nltk.word_tokenize(text)
        return [w for w in words if w.isalpha()]

    def _get_content_words(self, words: list[str]) -> list[str]:
        """Filter out stopwords to get content words."""
        return [w for w in words if w not in self.stopwords]

    def analyze_vocabulary(self, text: str) -> VocabularyStats:
        """Analyze vocabulary statistics of text."""
        words = self._tokenize(text)
        if not words:
            return VocabularyStats(
                total_words=0,
                unique_words=0,
                type_token_ratio=0,
                hapax_legomena=[],
                most_common=[],
                avg_word_length=0,
                long_words=[],
            )

        word_counts = Counter(words)
        unique_words = len(word_counts)
        total_words = len(words)

        # Type-token ratio (vocabulary richness)
        ttr = unique_words / total_words if total_words > 0 else 0

        # Hapax legomena (words appearing only once)
        hapax = [word for word, count in word_counts.items() if count == 1]

        # Most common (excluding stopwords)
        content_counts = Counter(self._get_content_words(words))
        most_common = content_counts.most_common(10)

        # Word lengths
        avg_length = sum(len(w) for w in words) / len(words) if words else 0
        long_words = list(set(w for w in words if len(w) >= 10))

        return VocabularyStats(
            total_words=total_words,
            unique_words=unique_words,
            type_token_ratio=ttr,
            hapax_legomena=hapax[:20],  # Limit to 20
            most_common=most_common,
            avg_word_length=avg_length,
            long_words=long_words[:10],
        )

    def _get_rhymes(self, word: str) -> set[str]:
        """Get all words that rhyme with the given word."""
        return set(pronouncing.rhymes(word.lower()))

    def analyze_rhymes(self, text: str) -> RhymeAnalysis:
        """Analyze rhyme patterns in text."""
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            return RhymeAnalysis(
                rhyme_pairs=[],
                rhyme_density=0,
                end_rhymes=[],
                internal_rhymes=[],
            )

        end_rhymes = []
        internal_rhymes = []
        all_rhyme_pairs = []

        # Get last word of each line
        line_end_words = []
        for line in lines:
            words = self._tokenize(line)
            if words:
                line_end_words.append(words[-1])

        # Find end rhymes (consecutive or ABAB patterns)
        for i, word1 in enumerate(line_end_words):
            rhymes_for_word = self._get_rhymes(word1)
            # Check next few lines
            for j in range(i + 1, min(i + 5, len(line_end_words))):
                word2 = line_end_words[j]
                if word2 in rhymes_for_word or word1 in self._get_rhymes(word2):
                    end_rhymes.append((word1, word2))
                    all_rhyme_pairs.append((word1, word2))

        # Find internal rhymes (within same line)
        for line in lines:
            words = self._tokenize(line)
            for i, word1 in enumerate(words):
                rhymes_for_word = self._get_rhymes(word1)
                for word2 in words[i + 1:]:
                    if word2 in rhymes_for_word:
                        internal_rhymes.append((word1, word2))
                        all_rhyme_pairs.append((word1, word2))

        # Rhyme density
        rhyme_density = len(all_rhyme_pairs) / len(lines) if lines else 0

        return RhymeAnalysis(
            rhyme_pairs=all_rhyme_pairs[:30],  # Limit output
            rhyme_density=rhyme_density,
            end_rhymes=end_rhymes[:15],
            internal_rhymes=internal_rhymes[:15],
        )

    def analyze_repetition(self, text: str) -> RepetitionAnalysis:
        """Analyze repeated phrases and patterns."""
        lines = [line.strip().lower() for line in text.split("\n") if line.strip()]
        if not lines:
            return RepetitionAnalysis(
                repeated_phrases=[],
                most_repeated_line=None,
                repetition_ratio=0,
            )

        # Count repeated lines
        line_counts = Counter(lines)
        repeated_lines = [(line, count) for line, count in line_counts.items() if count > 1]
        repeated_lines.sort(key=lambda x: x[1], reverse=True)

        most_repeated = repeated_lines[0] if repeated_lines else None

        # Find repeated phrases (3+ words)
        words = self._tokenize(text)
        phrase_counts = Counter()

        for phrase_len in range(3, 8):
            for i in range(len(words) - phrase_len + 1):
                phrase = " ".join(words[i:i + phrase_len])
                phrase_counts[phrase] += 1

        repeated_phrases = [
            (phrase, count) for phrase, count in phrase_counts.items()
            if count > 1
        ]
        repeated_phrases.sort(key=lambda x: (x[1], len(x[0].split())), reverse=True)

        # Repetition ratio
        unique_lines = len(line_counts)
        total_lines = len(lines)
        repetition_ratio = 1 - (unique_lines / total_lines) if total_lines > 0 else 0

        return RepetitionAnalysis(
            repeated_phrases=repeated_phrases[:10],
            most_repeated_line=most_repeated,
            repetition_ratio=repetition_ratio,
        )

    def analyze_song(self, transcription: TranscriptionResult) -> SongLinguistics:
        """Analyze all linguistic aspects of a song."""
        text = transcription.full_text

        return SongLinguistics(
            track_name=transcription.track_name,
            vocabulary=self.analyze_vocabulary(text),
            rhymes=self.analyze_rhymes(text),
            repetition=self.analyze_repetition(text),
        )

    def analyze_album(
        self,
        transcriptions: dict[str, TranscriptionResult],
    ) -> AlbumLinguistics:
        """Analyze linguistic patterns across the album."""
        songs = {}
        all_words_by_song = {}

        for track_name, transcription in transcriptions.items():
            songs[track_name] = self.analyze_song(transcription)
            all_words_by_song[track_name] = set(self._tokenize(transcription.full_text))

        if not songs:
            return AlbumLinguistics(
                songs={},
                album_vocabulary=VocabularyStats(0, 0, 0, [], [], 0, []),
                vocabulary_champion="",
                repetition_champion="",
                rhyme_champion="",
                shared_vocabulary=[],
                unique_to_songs={},
            )

        # Combine all lyrics for album-wide vocabulary
        all_text = " ".join(t.full_text for t in transcriptions.values())
        album_vocab = self.analyze_vocabulary(all_text)

        # Find champions
        vocab_champ = max(songs.items(), key=lambda x: x[1].vocabulary.type_token_ratio)[0]
        rep_champ = max(songs.items(), key=lambda x: x[1].repetition.repetition_ratio)[0]
        rhyme_champ = max(songs.items(), key=lambda x: x[1].rhymes.rhyme_density)[0]

        # Find shared vocabulary (content words in all songs)
        if all_words_by_song:
            shared = set.intersection(*all_words_by_song.values())
            shared_content = [w for w in shared if w not in self.stopwords]
        else:
            shared_content = []

        # Find words unique to each song
        unique_to_songs = {}
        for track_name, words in all_words_by_song.items():
            other_words = set()
            for other_track, other_track_words in all_words_by_song.items():
                if other_track != track_name:
                    other_words.update(other_track_words)
            unique = words - other_words - self.stopwords
            unique_to_songs[track_name] = list(unique)[:20]

        return AlbumLinguistics(
            songs=songs,
            album_vocabulary=album_vocab,
            vocabulary_champion=vocab_champ,
            repetition_champion=rep_champ,
            rhyme_champion=rhyme_champ,
            shared_vocabulary=shared_content[:20],
            unique_to_songs=unique_to_songs,
        )
