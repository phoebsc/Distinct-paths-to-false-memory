import csv
from collections import defaultdict

THEMES = {
    0: "Victorian/Edwardian social observation — characters navigating or being observed in social hierarchies, street scenes, drawing rooms, and pastoral settings. Formal, digressive prose with heavy character interiority.",
    1: "Casual dialogue paired with sensory description — characters conversing about life, love, or plans while moonlit gardens, wildlife, and domestic interiors provide atmosphere. Reflective and observational.",
    2: "Action, physical encounters, and vivid incidents — characters in confrontations, dramatic events, or purposeful physical activity. High narrative energy and momentum.",
    3: "Travel, arrival, and confrontation with terrain or strangers — characters journeying, reaching new places, and encountering obstacles or new people. Often includes landscape description.",
    4: "Romantic and passionate exchanges — declarations of love, courtship, romantic tension, and emotional peaks. Characters at the height of personal feeling.",
    5: "Tense dialogue and standoffs — characters in conflict, negotiation, or emotional deadlock, often within groups or crowds. Strong physical setting details.",
    6: "Youth, mischief, and community scenes — groups of young people (students, boys) in school or community incidents, moral dilemmas, and social observation with humor.",
    7: "Personal journeys and inner reflection alongside action — first-person or close accounts of travel, military service, and character interaction. Adventure-adjacent.",
    8: "Honor, dignity, and social judgment — aristocratic or military characters upholding or questioning honor, class, and propriety. Formal, dignified prose.",
    9: "Social hierarchy, power, and politics — governing bodies, social rankings, power dynamics, and abstract discussions of authority or class.",
    10: "Dramatic confrontations and outbursts — violent or passionate outbursts, investigations, and characters at emotional extremes. Intense, urgent prose.",
    11: "Emotional revelations and character judgments — characters making moral assessments, expressing strong feeling, or revealing inner states. Often features female characters at emotional turning points.",
    12: "Everyday domestic and mundane scenes — kitchens, stores, household objects, business dealings. Characters in ordinary social settings with everyday concerns.",
    13: "Investigations, secrets, and social revelation — characters discovering or disclosing information, investigating others, and uncovering hidden truths. Surprise and unmasking.",
    14: "Varied social encounters with physical or emotional tension — awkward, tender, or contentious interactions across a wide range of settings and relationships.",
    15: "Decisive moments and authoritative confrontations — characters delivering ultimatums, making firm decisions, or navigating institutional or interpersonal authority.",
    16: "Household and personal scenes with moral weight — domestic interiors, private moments, and personal decisions carrying emotional or ethical stakes.",
    17: "Personal negotiations and emotional partings — one-on-one encounters involving negotiation, farewell, confrontation, or the sharing of difficult news.",
    18: "Family and intimate relationship scenes — domestic moments involving mothers, children, partners, and close companions. Emotional warmth or anxiety within close bonds.",
    19: "Casual first-person recollections and everyday observation — narrators recalling everyday scenes, characters gossiping or sharing memories. Often light or humorous in tone.",
    20: "Conversations involving misunderstanding, planning, or negotiation — characters talking at cross-purposes, devising schemes, or discussing uncertain futures.",
    21: "Loyalty, love, and social obligation — characters navigating competing loyalties, romantic or political obligation, and social expectation under pressure.",
    22: "Suspense, secrecy, and hidden tension — characters hiding, plotting, or under pressure. Often involves concealment of identity, plans, or intentions.",
    23: "Memory, loss, and resilience — characters reflecting on past suffering, long separation, civil conflict, or enduring personal bonds. Contemplative tone.",
    24: "Reunion, revelation, and physical encounter — characters reuniting after absence or experiencing moments of sharp recognition and emotional intensity.",
    25: "Historical dramatic encounters — military strategy, courtly politics, and formal social scenes in historical or period settings. High-stakes maneuvering.",
    26: "Emotional revelations in intimate relationships — characters confessing, confronting, or receiving unexpected news from those close to them.",
    27: "Community action and family tension — households, families, or communities acting together or facing internal conflict. Often chaotic or emotionally charged.",
    28: "Social judgment and moral assessment — characters judging others' character, delivering verdicts (formal or informal), or navigating moral complexity.",
    29: "Reflection on time, nature, and uncertainty — characters contemplating the passage of time, natural landscapes, or unresolved circumstances. Pastoral or elegiac tone.",
    30: "Turning points and consequential decisions — characters at personal crossroads, making life-altering choices, or experiencing dramatic reversals of fortune.",
}

# Load text windows per cluster
text_windows = defaultdict(list)
with open("closest_text_windows_per_cluster.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        cluster = int(row["cluster"])
        text_windows[cluster].append({
            "rank": int(row["rank_in_cluster"]),
            "cosine": float(row["cosine_to_cluster_centroid"]),
            "text": row["text_window"],
        })

# Load story events per cluster (grouped by closest_centroid_cluster)
story_events = defaultdict(list)
with open("story_event_closest_centroid.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        try:
            cluster = int(row["closest_centroid_cluster"])
        except (ValueError, KeyError):
            continue
        story_events[cluster].append({
            "story_id": row["story_id"],
            "event_id": row["event_id"],
            "similarity": float(row["closest_centroid_similarity"]),
            "text": row["story_text"],
        })

all_clusters = sorted(set(text_windows.keys()) | set(story_events.keys()))

# Build HTML
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

rows_html = ""
for c in all_clusters:
    theme = THEMES.get(c, "No theme synthesized.")
    windows = text_windows.get(c, [])
    events = story_events.get(c, [])

    # Text windows section
    win_html = ""
    for w in windows:
        win_html += f"""
        <div class="window-item">
          <span class="rank">#{w['rank']}</span>
          <span class="cosine">(sim={w['cosine']:.3f})</span>
          <p class="window-text">{esc(w['text'])}</p>
        </div>"""

    # Story events section
    ev_html = ""
    if events:
        for e in events:
            ev_html += f"""
        <div class="event-item">
          <span class="event-label">{esc(e['story_id'])} · event {esc(e['event_id'])}</span>
          <span class="cosine">(sim={e['similarity']:.3f})</span>
          <p class="event-text">{esc(e['text'])}</p>
        </div>"""
    else:
        ev_html = '<p class="no-events">No story events assigned to this cluster.</p>'

    rows_html += f"""
  <details class="cluster-block" id="cluster-{c}">
    <summary class="cluster-header">
      <span class="cluster-id">Cluster {c}</span>
      <span class="cluster-counts">{len(windows)} windows · {len(events)} story events</span>
      <span class="cluster-theme">{esc(theme)}</span>
    </summary>
    <div class="cluster-body">
      <section>
        <h3>Theme Synthesis</h3>
        <p class="theme-full">{esc(theme)}</p>
      </section>
      <section>
        <h3>Closest Text Windows from Corpus ({len(windows)})</h3>
        <div class="windows-list">{win_html}</div>
      </section>
      <section>
        <h3>Story Events Assigned to This Cluster ({len(events)})</h3>
        <div class="events-list">{ev_html}</div>
      </section>
    </div>
  </details>"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NarrativeXL Cluster Explorer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f4f5f7; color: #222; line-height: 1.5; }}
  header {{ background: #1a1a2e; color: #eee; padding: 20px 32px; }}
  header h1 {{ font-size: 1.4rem; font-weight: 600; }}
  header p {{ font-size: 0.85rem; color: #aaa; margin-top: 4px; }}
  main {{ max-width: 1100px; margin: 24px auto; padding: 0 16px; }}

  .cluster-block {{ background: #fff; border: 1px solid #dde; border-radius: 8px; margin-bottom: 12px; overflow: hidden; }}
  .cluster-header {{ display: flex; align-items: baseline; gap: 12px; padding: 14px 20px; cursor: pointer; list-style: none; user-select: none; }}
  .cluster-header::-webkit-details-marker {{ display: none; }}
  .cluster-header::before {{ content: "▶"; font-size: 0.75rem; color: #888; transition: transform 0.15s; flex-shrink: 0; }}
  details[open] > .cluster-header::before {{ transform: rotate(90deg); }}
  .cluster-id {{ font-size: 1rem; font-weight: 700; color: #1a1a2e; flex-shrink: 0; }}
  .cluster-counts {{ font-size: 0.75rem; color: #888; flex-shrink: 0; }}
  .cluster-theme {{ font-size: 0.85rem; color: #444; font-style: italic; }}

  .cluster-body {{ padding: 0 20px 20px; border-top: 1px solid #eee; }}
  .cluster-body section {{ margin-top: 18px; }}
  .cluster-body h3 {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; color: #888; margin-bottom: 10px; }}

  .theme-full {{ background: #f0f4ff; border-left: 3px solid #4a6cf7; padding: 10px 14px; border-radius: 4px; font-size: 0.9rem; }}

  .windows-list, .events-list {{ display: flex; flex-direction: column; gap: 8px; }}
  .window-item, .event-item {{ background: #fafafa; border: 1px solid #eee; border-radius: 6px; padding: 10px 14px; }}
  .rank {{ font-size: 0.75rem; font-weight: 700; color: #4a6cf7; margin-right: 6px; }}
  .event-label {{ font-size: 0.75rem; font-weight: 700; color: #c25b3f; margin-right: 6px; }}
  .cosine {{ font-size: 0.72rem; color: #aaa; margin-right: 8px; }}
  .window-text, .event-text {{ font-size: 0.85rem; margin-top: 6px; color: #333; }}
  .no-events {{ font-size: 0.85rem; color: #aaa; font-style: italic; }}
</style>
</head>
<body>
<header>
  <h1>NarrativeXL Cluster Explorer</h1>
  <p>{len(all_clusters)} clusters · each panel shows the closest corpus text windows and story events assigned by centroid similarity</p>
</header>
<main>
{rows_html}
</main>
</body>
</html>"""

out_path = "cluster_explorer.html"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"Written {len(html):,} chars to {out_path}")
print(f"Clusters: {all_clusters}")
