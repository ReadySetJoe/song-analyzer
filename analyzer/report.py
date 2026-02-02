"""Report generation - terminal output, JSON export, and HTML reports."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from jinja2 import Template
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .linguistics import AlbumLinguistics
from .sentiment import AlbumSentiment
from .themes import AlbumThemes

console = Console()


def dataclass_to_dict(obj: Any) -> Any:
    """Convert dataclasses to dictionaries recursively."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: dataclass_to_dict(v) for k, v in asdict(obj).items()}
    elif isinstance(obj, dict):
        return {k: dataclass_to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(item) for item in obj]
    elif isinstance(obj, Path):
        return str(obj)
    return obj


class ReportGenerator:
    """Generates analysis reports in multiple formats."""

    def __init__(
        self,
        sentiment: AlbumSentiment,
        linguistics: AlbumLinguistics,
        themes: AlbumThemes,
        album_name: str = "Album",
    ):
        self.sentiment = sentiment
        self.linguistics = linguistics
        self.themes = themes
        self.album_name = album_name

    def _get_surprising_insights(self) -> dict[str, Any]:
        """Generate the 'surprising' insights."""
        insights = {}

        # Emotional Rollercoaster Score
        from .sentiment import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        rollercoaster = analyzer.get_emotional_rollercoaster_score(self.sentiment)
        insights["emotional_rollercoaster"] = {
            "score": round(rollercoaster, 2),
            "description": self._describe_rollercoaster(rollercoaster),
        }

        # Vocabulary Showoff Index
        if self.linguistics.songs:
            vocab_scores = {
                name: song.vocabulary.type_token_ratio
                for name, song in self.linguistics.songs.items()
            }
            showoff = max(vocab_scores.items(), key=lambda x: x[1])
            insights["vocabulary_showoff"] = {
                "track": showoff[0],
                "score": round(showoff[1], 3),
                "unique_words": self.linguistics.songs[showoff[0]].vocabulary.unique_words,
            }

        # Broken Record Award (most repetitive)
        if self.linguistics.songs:
            rep_scores = {
                name: song.repetition.repetition_ratio
                for name, song in self.linguistics.songs.items()
            }
            broken_record = max(rep_scores.items(), key=lambda x: x[1])
            insights["broken_record"] = {
                "track": broken_record[0],
                "repetition_ratio": round(broken_record[1], 2),
                "most_repeated": self.linguistics.songs[broken_record[0]].repetition.most_repeated_line,
            }

        # Rhyme Density Champion
        if self.linguistics.songs:
            rhyme_scores = {
                name: song.rhymes.rhyme_density
                for name, song in self.linguistics.songs.items()
            }
            rhyme_champ = max(rhyme_scores.items(), key=lambda x: x[1])
            insights["rhyme_champion"] = {
                "track": rhyme_champ[0],
                "rhymes_per_line": round(rhyme_champ[1], 2),
            }

        # Mood Whiplash
        if self.sentiment.biggest_mood_shift:
            t1, t2, shift = self.sentiment.biggest_mood_shift
            insights["mood_whiplash"] = {
                "from_track": t1,
                "to_track": t2,
                "shift_magnitude": round(shift, 2),
            }

        # The Outlier
        if self.themes.thematic_outlier:
            insights["thematic_outlier"] = {
                "track": self.themes.thematic_outlier,
                "description": "Most thematically distinct song on the album",
            }

        # Album Thesis
        from .themes import ThematicAnalyzer
        theme_analyzer = ThematicAnalyzer()
        insights["album_thesis"] = theme_analyzer.generate_album_thesis(self.themes)

        return insights

    def _describe_rollercoaster(self, score: float) -> str:
        """Get a description for the rollercoaster score."""
        if score < 0.2:
            return "Emotionally consistent - the album maintains a steady mood"
        elif score < 0.4:
            return "Gentle waves - some emotional variation but mostly stable"
        elif score < 0.6:
            return "Dynamic range - good emotional variety across tracks"
        elif score < 0.8:
            return "Wild ride - significant emotional swings throughout"
        else:
            return "Emotional whiplash - extreme mood changes between tracks"

    def print_terminal_report(self):
        """Print a rich-formatted report to the terminal."""
        insights = self._get_surprising_insights()

        # Header
        console.print()
        console.print(Panel(
            f"[bold cyan]{self.album_name}[/bold cyan]\n[dim]Album Analysis Report[/dim]",
            expand=False,
        ))

        # Surprising Insights Section
        console.print("\n[bold yellow]SURPRISING INSIGHTS[/bold yellow]")
        console.print()

        # Emotional Rollercoaster
        er = insights.get("emotional_rollercoaster", {})
        console.print(f"[cyan]Emotional Rollercoaster Score:[/cyan] {er.get('score', 'N/A')}/1.0")
        console.print(f"  {er.get('description', '')}")
        console.print()

        # Vocabulary Showoff
        vs = insights.get("vocabulary_showoff", {})
        if vs:
            console.print(f"[cyan]Vocabulary Showoff:[/cyan] {vs.get('track', 'N/A')}")
            console.print(f"  Type-token ratio: {vs.get('score', 'N/A')} ({vs.get('unique_words', 0)} unique words)")
        console.print()

        # Broken Record
        br = insights.get("broken_record", {})
        if br:
            console.print(f"[cyan]Broken Record Award:[/cyan] {br.get('track', 'N/A')}")
            rep = br.get('most_repeated')
            if rep:
                console.print(f"  Most repeated: \"{rep[0][:50]}...\" ({rep[1]}x)")
        console.print()

        # Rhyme Champion
        rc = insights.get("rhyme_champion", {})
        if rc:
            console.print(f"[cyan]Rhyme Density Champion:[/cyan] {rc.get('track', 'N/A')}")
            console.print(f"  {rc.get('rhymes_per_line', 0)} rhymes per line")
        console.print()

        # Mood Whiplash
        mw = insights.get("mood_whiplash", {})
        if mw:
            console.print(f"[cyan]Biggest Mood Whiplash:[/cyan]")
            console.print(f"  {mw.get('from_track')} -> {mw.get('to_track')} (shift: {mw.get('shift_magnitude')})")
        console.print()

        # Thematic Outlier
        to = insights.get("thematic_outlier", {})
        if to:
            console.print(f"[cyan]The Outlier:[/cyan] {to.get('track', 'N/A')}")
            console.print(f"  {to.get('description', '')}")
        console.print()

        # Album Thesis
        console.print(f"[cyan]Album Thesis:[/cyan]")
        console.print(f"  {insights.get('album_thesis', 'N/A')}")
        console.print()

        # Per-Song Summary Table
        console.print("[bold yellow]SONG-BY-SONG SUMMARY[/bold yellow]")
        table = Table(show_header=True, header_style="bold")
        table.add_column("Track")
        table.add_column("Sentiment", justify="center")
        table.add_column("Vocabulary", justify="center")
        table.add_column("Rhyme Density", justify="center")
        table.add_column("Repetition", justify="center")

        for track_name in self.sentiment.songs.keys():
            sent = self.sentiment.songs[track_name]
            ling = self.linguistics.songs.get(track_name)

            sentiment_emoji = self._sentiment_indicator(sent.overall.compound)
            vocab_score = f"{ling.vocabulary.type_token_ratio:.2f}" if ling else "N/A"
            rhyme_score = f"{ling.rhymes.rhyme_density:.2f}" if ling else "N/A"
            rep_score = f"{ling.repetition.repetition_ratio:.0%}" if ling else "N/A"

            table.add_row(
                track_name[:30],
                sentiment_emoji,
                vocab_score,
                rhyme_score,
                rep_score,
            )

        console.print(table)
        console.print()

    def _sentiment_indicator(self, compound: float) -> str:
        """Get a text indicator for sentiment."""
        if compound >= 0.5:
            return "[green]++[/green]"
        elif compound >= 0.1:
            return "[green]+[/green]"
        elif compound <= -0.5:
            return "[red]--[/red]"
        elif compound <= -0.1:
            return "[red]-[/red]"
        return "[yellow]~[/yellow]"

    def export_json(self, output_path: Path) -> Path:
        """Export complete analysis to JSON."""
        output_path = Path(output_path)

        data = {
            "album_name": self.album_name,
            "insights": self._get_surprising_insights(),
            "sentiment": dataclass_to_dict(self.sentiment),
            "linguistics": dataclass_to_dict(self.linguistics),
            "themes": dataclass_to_dict(self.themes),
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        return output_path

    def _create_emotional_journey_chart(self) -> str:
        """Create a Plotly chart of the emotional journey."""
        tracks = [t for t, _ in self.sentiment.emotional_journey]
        scores = [s for _, s in self.sentiment.emotional_journey]

        fig = go.Figure()

        # Add line with markers
        fig.add_trace(go.Scatter(
            x=tracks,
            y=scores,
            mode='lines+markers',
            name='Sentiment',
            line=dict(color='#6366f1', width=3),
            marker=dict(size=10),
        ))

        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

        fig.update_layout(
            title="Emotional Journey Across the Album",
            xaxis_title="Track",
            yaxis_title="Sentiment Score",
            yaxis=dict(range=[-1, 1]),
            template="plotly_white",
            height=400,
        )

        return fig.to_html(full_html=False, include_plotlyjs='cdn')

    def _create_vocabulary_chart(self) -> str:
        """Create a vocabulary comparison bar chart."""
        tracks = list(self.linguistics.songs.keys())
        ttr_scores = [self.linguistics.songs[t].vocabulary.type_token_ratio for t in tracks]
        unique_counts = [self.linguistics.songs[t].vocabulary.unique_words for t in tracks]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=tracks,
            y=ttr_scores,
            name='Type-Token Ratio',
            marker_color='#8b5cf6',
        ))

        fig.update_layout(
            title="Vocabulary Richness by Track",
            xaxis_title="Track",
            yaxis_title="Type-Token Ratio",
            template="plotly_white",
            height=400,
        )

        return fig.to_html(full_html=False, include_plotlyjs=False)

    def _create_theme_chart(self) -> str:
        """Create a theme distribution visualization."""
        if not self.themes.global_topics:
            return "<p>No themes detected</p>"

        # Create heatmap of song-topic relationships
        tracks = list(self.themes.songs.keys())
        topics = [f"Topic {t.id}: {', '.join(t.words[:3])}" for t in self.themes.global_topics]

        z_data = []
        for track in tracks:
            song = self.themes.songs[track]
            if song.topic_distribution:
                z_data.append(song.topic_distribution)
            else:
                z_data.append([0] * len(topics))

        fig = go.Figure(data=go.Heatmap(
            z=z_data,
            x=topics,
            y=tracks,
            colorscale='Viridis',
        ))

        fig.update_layout(
            title="Thematic DNA - Topic Distribution by Track",
            xaxis_title="Topic",
            yaxis_title="Track",
            template="plotly_white",
            height=400,
        )

        return fig.to_html(full_html=False, include_plotlyjs=False)

    def generate_html_report(self, output_path: Path) -> Path:
        """Generate an interactive HTML report."""
        output_path = Path(output_path)
        insights = self._get_surprising_insights()

        # Generate charts
        emotional_chart = self._create_emotional_journey_chart()
        vocabulary_chart = self._create_vocabulary_chart()
        theme_chart = self._create_theme_chart()

        template = Template(HTML_TEMPLATE)
        html_content = template.render(
            album_name=self.album_name,
            insights=insights,
            sentiment=self.sentiment,
            linguistics=self.linguistics,
            themes=self.themes,
            emotional_chart=emotional_chart,
            vocabulary_chart=vocabulary_chart,
            theme_chart=theme_chart,
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return output_path


HTML_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ album_name }} - Analysis Report</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {
            --bg: #0f172a;
            --surface: #1e293b;
            --primary: #6366f1;
            --secondary: #8b5cf6;
            --text: #e2e8f0;
            --muted: #94a3b8;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.6;
            padding: 2rem;
        }
        .container { max-width: 1200px; margin: 0 auto; }
        h1 { font-size: 2.5rem; margin-bottom: 0.5rem; color: var(--primary); }
        h2 { font-size: 1.5rem; margin: 2rem 0 1rem; color: var(--secondary); }
        h3 { font-size: 1.1rem; margin: 1rem 0 0.5rem; color: var(--text); }
        .subtitle { color: var(--muted); margin-bottom: 2rem; }
        .card {
            background: var(--surface);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; }
        .insight-card {
            background: linear-gradient(135deg, var(--surface), #2d3748);
            border-radius: 12px;
            padding: 1.25rem;
            border-left: 4px solid var(--primary);
        }
        .insight-title { font-size: 0.85rem; color: var(--muted); text-transform: uppercase; }
        .insight-value { font-size: 1.5rem; font-weight: bold; color: var(--primary); margin: 0.25rem 0; }
        .insight-detail { font-size: 0.9rem; color: var(--muted); }
        .chart-container { margin: 1.5rem 0; }
        table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
        th, td { padding: 0.75rem; text-align: left; border-bottom: 1px solid #334155; }
        th { color: var(--muted); font-weight: 500; }
        .positive { color: #22c55e; }
        .negative { color: #ef4444; }
        .neutral { color: #eab308; }
        .tag {
            display: inline-block;
            background: var(--primary);
            color: white;
            padding: 0.25rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            margin: 0.25rem;
        }
        .thesis {
            font-style: italic;
            font-size: 1.1rem;
            padding: 1rem;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(139, 92, 246, 0.2));
            border-radius: 8px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>{{ album_name }}</h1>
        <p class="subtitle">Album Analysis Report</p>

        <h2>Surprising Insights</h2>
        <div class="grid">
            <div class="insight-card">
                <div class="insight-title">Emotional Rollercoaster</div>
                <div class="insight-value">{{ insights.emotional_rollercoaster.score }}/1.0</div>
                <div class="insight-detail">{{ insights.emotional_rollercoaster.description }}</div>
            </div>
            {% if insights.vocabulary_showoff %}
            <div class="insight-card">
                <div class="insight-title">Vocabulary Showoff</div>
                <div class="insight-value">{{ insights.vocabulary_showoff.track }}</div>
                <div class="insight-detail">{{ insights.vocabulary_showoff.unique_words }} unique words (TTR: {{ insights.vocabulary_showoff.score }})</div>
            </div>
            {% endif %}
            {% if insights.broken_record %}
            <div class="insight-card">
                <div class="insight-title">Broken Record Award</div>
                <div class="insight-value">{{ insights.broken_record.track }}</div>
                <div class="insight-detail">{{ (insights.broken_record.repetition_ratio * 100)|round }}% repetition ratio</div>
            </div>
            {% endif %}
            {% if insights.rhyme_champion %}
            <div class="insight-card">
                <div class="insight-title">Rhyme Champion</div>
                <div class="insight-value">{{ insights.rhyme_champion.track }}</div>
                <div class="insight-detail">{{ insights.rhyme_champion.rhymes_per_line }} rhymes per line</div>
            </div>
            {% endif %}
            {% if insights.mood_whiplash %}
            <div class="insight-card">
                <div class="insight-title">Mood Whiplash</div>
                <div class="insight-value">{{ insights.mood_whiplash.from_track }} &rarr; {{ insights.mood_whiplash.to_track }}</div>
                <div class="insight-detail">Shift magnitude: {{ insights.mood_whiplash.shift_magnitude }}</div>
            </div>
            {% endif %}
            {% if insights.thematic_outlier %}
            <div class="insight-card">
                <div class="insight-title">The Outlier</div>
                <div class="insight-value">{{ insights.thematic_outlier.track }}</div>
                <div class="insight-detail">Most thematically distinct</div>
            </div>
            {% endif %}
        </div>

        <div class="card">
            <h3>Album Thesis</h3>
            <p class="thesis">{{ insights.album_thesis }}</p>
        </div>

        <h2>Emotional Journey</h2>
        <div class="card">
            <div class="chart-container">{{ emotional_chart|safe }}</div>
        </div>

        <h2>Vocabulary Analysis</h2>
        <div class="card">
            <div class="chart-container">{{ vocabulary_chart|safe }}</div>
        </div>

        <h2>Thematic DNA</h2>
        <div class="card">
            <div class="chart-container">{{ theme_chart|safe }}</div>
            {% if themes.recurring_motifs %}
            <h3>Recurring Motifs</h3>
            <div>
                {% for motif in themes.recurring_motifs[:10] %}
                <span class="tag">{{ motif }}</span>
                {% endfor %}
            </div>
            {% endif %}
        </div>

        <h2>Song-by-Song Breakdown</h2>
        <div class="card">
            <table>
                <thead>
                    <tr>
                        <th>Track</th>
                        <th>Sentiment</th>
                        <th>Vocabulary (TTR)</th>
                        <th>Rhyme Density</th>
                        <th>Repetition</th>
                    </tr>
                </thead>
                <tbody>
                    {% for track_name, song in sentiment.songs.items() %}
                    <tr>
                        <td>{{ track_name }}</td>
                        <td class="{% if song.overall.compound > 0.1 %}positive{% elif song.overall.compound < -0.1 %}negative{% else %}neutral{% endif %}">
                            {{ '%.2f'|format(song.overall.compound) }}
                        </td>
                        <td>{{ '%.3f'|format(linguistics.songs[track_name].vocabulary.type_token_ratio) if track_name in linguistics.songs else 'N/A' }}</td>
                        <td>{{ '%.2f'|format(linguistics.songs[track_name].rhymes.rhyme_density) if track_name in linguistics.songs else 'N/A' }}</td>
                        <td>{{ '%d%%'|format(linguistics.songs[track_name].repetition.repetition_ratio * 100) if track_name in linguistics.songs else 'N/A' }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>

        <footer style="text-align: center; margin-top: 3rem; color: var(--muted);">
            <p>Generated by Song Analyzer</p>
        </footer>
    </div>
</body>
</html>
'''
