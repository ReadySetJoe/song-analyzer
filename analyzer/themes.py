"""Thematic analysis using topic modeling and keyword extraction."""

from dataclasses import dataclass, field

import nltk
import numpy as np
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .transcriber import TranscriptionResult

# Ensure stopwords are available
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)


@dataclass
class Topic:
    """A discovered topic with its top words."""
    id: int
    words: list[str]
    weight: float = 0.0


@dataclass
class SongThemes:
    """Thematic analysis for a single song."""
    track_name: str
    keywords: list[tuple[str, float]]  # (word, tfidf score)
    dominant_topics: list[Topic]
    topic_distribution: list[float]


@dataclass
class AlbumThemes:
    """Album-wide thematic analysis."""
    songs: dict[str, SongThemes]
    global_topics: list[Topic]
    theme_clusters: dict[int, list[str]]  # topic_id -> track_names
    album_keywords: list[tuple[str, float]]
    thematic_outlier: str | None  # Most thematically different song
    recurring_motifs: list[str]  # Phrases/words appearing across many songs


class ThematicAnalyzer:
    """Analyzes themes and topics across lyrics using NLP techniques."""

    def __init__(self, n_topics: int = 5):
        """
        Initialize the thematic analyzer.

        Args:
            n_topics: Number of topics to discover
        """
        self.n_topics = n_topics
        self.stopwords = list(nltk.corpus.stopwords.words("english"))
        # Add common filler words in lyrics
        self.stopwords.extend([
            "oh", "yeah", "la", "na", "da", "hey", "ah", "uh",
            "ooh", "whoa", "gonna", "wanna", "gotta", "cause",
            "em", "ya", "yo", "baby", "mmm", "hm"
        ])

    def extract_keywords(
        self,
        text: str,
        top_n: int = 10,
    ) -> list[tuple[str, float]]:
        """
        Extract keywords from text using TF-IDF.

        Args:
            text: Text to analyze
            top_n: Number of keywords to return

        Returns:
            List of (keyword, score) tuples
        """
        if not text.strip():
            return []

        vectorizer = TfidfVectorizer(
            stop_words=self.stopwords,
            max_features=100,
            ngram_range=(1, 2),
        )

        try:
            tfidf_matrix = vectorizer.fit_transform([text])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]

            keyword_scores = list(zip(feature_names, scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)

            return keyword_scores[:top_n]
        except ValueError:
            return []

    def discover_topics(
        self,
        texts: list[str],
        method: str = "lda",
    ) -> tuple[list[Topic], np.ndarray]:
        """
        Discover topics across multiple texts.

        Args:
            texts: List of documents (lyrics)
            method: 'lda' or 'nmf'

        Returns:
            Tuple of (topics, document-topic matrix)
        """
        if not texts or all(not t.strip() for t in texts):
            return [], np.array([])

        # Vectorize texts
        vectorizer = CountVectorizer(
            stop_words=self.stopwords,
            max_features=500,
            min_df=1,
            max_df=0.95,
        )

        try:
            doc_term_matrix = vectorizer.fit_transform(texts)
        except ValueError:
            return [], np.array([])

        feature_names = vectorizer.get_feature_names_out()

        # Apply topic modeling
        n_topics = min(self.n_topics, len(texts), doc_term_matrix.shape[1])
        if n_topics < 2:
            return [], np.array([])

        if method == "lda":
            model = LatentDirichletAllocation(
                n_components=n_topics,
                random_state=42,
                max_iter=20,
            )
        else:  # nmf
            model = NMF(
                n_components=n_topics,
                random_state=42,
                max_iter=200,
            )

        doc_topic_matrix = model.fit_transform(doc_term_matrix)

        # Extract topics
        topics = []
        for idx, topic_weights in enumerate(model.components_):
            top_word_indices = topic_weights.argsort()[-8:][::-1]
            top_words = [feature_names[i] for i in top_word_indices]
            topics.append(Topic(
                id=idx,
                words=top_words,
                weight=float(topic_weights.sum()),
            ))

        return topics, doc_topic_matrix

    def analyze_song(
        self,
        transcription: TranscriptionResult,
        global_topics: list[Topic],
        topic_distribution: list[float],
    ) -> SongThemes:
        """Analyze themes in a single song."""
        keywords = self.extract_keywords(transcription.full_text)

        # Get dominant topics (above average weight)
        if topic_distribution:
            avg_weight = np.mean(topic_distribution)
            dominant = [
                Topic(id=i, words=global_topics[i].words, weight=w)
                for i, w in enumerate(topic_distribution)
                if w > avg_weight
            ]
            dominant.sort(key=lambda t: t.weight, reverse=True)
        else:
            dominant = []

        return SongThemes(
            track_name=transcription.track_name,
            keywords=keywords,
            dominant_topics=dominant[:3],
            topic_distribution=list(topic_distribution) if len(topic_distribution) else [],
        )

    def analyze_album(
        self,
        transcriptions: dict[str, TranscriptionResult],
    ) -> AlbumThemes:
        """
        Analyze themes across an entire album.

        Args:
            transcriptions: Dictionary mapping track names to transcriptions

        Returns:
            AlbumThemes with per-song and album-wide analysis
        """
        if not transcriptions:
            return AlbumThemes(
                songs={},
                global_topics=[],
                theme_clusters={},
                album_keywords=[],
                thematic_outlier=None,
                recurring_motifs=[],
            )

        # Prepare texts
        track_names = list(transcriptions.keys())
        texts = [transcriptions[name].full_text for name in track_names]

        # Discover global topics
        global_topics, doc_topic_matrix = self.discover_topics(texts)

        # Analyze each song
        songs = {}
        for i, track_name in enumerate(track_names):
            topic_dist = doc_topic_matrix[i] if len(doc_topic_matrix) > 0 else []
            songs[track_name] = self.analyze_song(
                transcriptions[track_name],
                global_topics,
                topic_dist,
            )

        # Cluster songs by dominant topic
        theme_clusters: dict[int, list[str]] = {t.id: [] for t in global_topics}
        for track_name, song in songs.items():
            if song.topic_distribution:
                dominant_topic = int(np.argmax(song.topic_distribution))
                if dominant_topic in theme_clusters:
                    theme_clusters[dominant_topic].append(track_name)

        # Find thematic outlier (song with most unique topic distribution)
        outlier = None
        if len(doc_topic_matrix) > 1:
            # Calculate average distribution
            avg_dist = np.mean(doc_topic_matrix, axis=0)
            # Find song furthest from average
            distances = [
                np.linalg.norm(doc_topic_matrix[i] - avg_dist)
                for i in range(len(track_names))
            ]
            outlier_idx = int(np.argmax(distances))
            outlier = track_names[outlier_idx]

        # Extract album-wide keywords
        all_text = " ".join(texts)
        album_keywords = self.extract_keywords(all_text, top_n=15)

        # Find recurring motifs (words appearing in many songs)
        word_song_count: dict[str, int] = {}
        for text in texts:
            words = set(text.lower().split())
            for word in words:
                if word not in self.stopwords and len(word) > 3:
                    word_song_count[word] = word_song_count.get(word, 0) + 1

        # Motifs appear in at least half the songs
        threshold = len(texts) / 2
        recurring_motifs = [
            word for word, count in word_song_count.items()
            if count >= threshold
        ]
        recurring_motifs.sort(key=lambda w: word_song_count[w], reverse=True)

        return AlbumThemes(
            songs=songs,
            global_topics=global_topics,
            theme_clusters=theme_clusters,
            album_keywords=album_keywords,
            thematic_outlier=outlier,
            recurring_motifs=recurring_motifs[:20],
        )

    def generate_album_thesis(self, themes: AlbumThemes) -> str:
        """
        Generate a one-paragraph summary of the album's themes.

        Args:
            themes: AlbumThemes analysis

        Returns:
            Human-readable summary of central themes
        """
        if not themes.global_topics:
            return "Unable to determine themes from the lyrics."

        # Get top keywords
        top_keywords = [kw for kw, _ in themes.album_keywords[:5]]

        # Get topic words
        topic_words = []
        for topic in themes.global_topics[:3]:
            topic_words.extend(topic.words[:3])

        # Combine unique theme words
        theme_words = list(dict.fromkeys(top_keywords + topic_words))[:8]

        # Build thesis
        thesis_parts = []

        if themes.recurring_motifs:
            motifs = ", ".join(themes.recurring_motifs[:3])
            thesis_parts.append(f"The album explores recurring motifs of {motifs}")

        if theme_words:
            themes_str = ", ".join(theme_words[:5])
            thesis_parts.append(f"Central themes include {themes_str}")

        if themes.thematic_outlier:
            thesis_parts.append(
                f"'{themes.thematic_outlier}' stands out as thematically distinct"
            )

        if thesis_parts:
            return ". ".join(thesis_parts) + "."
        return "The album presents a cohesive thematic vision."
