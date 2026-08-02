from collections import defaultdict, Counter
from typing import List

from src.common import Observation


def fuse_attributes(attrs: List[Observation]) -> dict:
    by_field = defaultdict(list)

    for obs in attrs:
        by_field[obs.key].append(obs)

    result = {}
    confs = []

    for field in ("tip", "renk", "plaka"):
        field_obs = by_field.get(field, [])

        if not field_obs:
            if field == "plaka":
                result[field] = "tespit edilemedi"
            else:
                result[field] = ""

            confs.append(0.0)
            continue

        if field == "plaka":
            valid = [
                o for o in field_obs
                if o.value and o.value != "tespit edilemedi"
            ]

            if valid:
                counts = Counter(o.value for o in valid)
                best_value = max(
                    counts,
                    key=lambda v: (
                        counts[v],
                        sum(o.confidence for o in valid if o.value == v),
                    ),
                )

                best_confs = [o.confidence for o in valid if o.value == best_value]
                result[field] = best_value
                confs.append(max(best_confs) if best_confs else 0.0)

            else:
                result[field] = "tespit edilemedi"
                confs.append(0.0)

        else:
            score = defaultdict(float)

            for obs in field_obs:
                if not obs.value:
                    continue

                score[obs.value] += obs.confidence

            if not score:
                result[field] = ""
                confs.append(0.0)
                continue

            best_value = max(score, key=score.get)
            best_confs = [obs.confidence for obs in field_obs if obs.value == best_value]

            result[field] = best_value
            confs.append(sum(best_confs) / len(best_confs) if best_confs else 0.0)

    result["confidence_score"] = round(sum(confs) / len(confs), 4) if confs else 0.0

    return result


def _peak(kategori, etiket, group):
    first = min(group, key=lambda o: o.t)
    best = max(group, key=lambda o: o.confidence)

    return {
        "zaman_saniye": round(first.t, 1),
        "kategori": kategori,
        "etiket": etiket,
        "confidence_score": round(float(best.confidence), 4),
    }


def group_events(events: List[Observation], gap: float = 1.5) -> List[dict]:
    if not events:
        return []

    grouped = defaultdict(list)

    for obs in events:
        grouped[(obs.key, obs.value)].append(obs)

    output = []

    for (kategori, etiket), obs_list in grouped.items():
        obs_list.sort(key=lambda o: o.t)

        current = [obs_list[0]]

        for obs in obs_list[1:]:
            if obs.t - current[-1].t <= gap:
                current.append(obs)
            else:
                output.append(_peak(kategori, etiket, current))
                current = [obs]

        output.append(_peak(kategori, etiket, current))

    output.sort(key=lambda x: x["zaman_saniye"])

    return output


def fuse(observations: List[Observation], video_id: str) -> dict:
    attrs = [obs for obs in observations if obs.kind == "attribute"]
    events = [obs for obs in observations if obs.kind == "event"]

    return {
        "video_id": video_id,
        "arac_bilgisi": fuse_attributes(attrs),
        "tespitler": group_events(events),
    }