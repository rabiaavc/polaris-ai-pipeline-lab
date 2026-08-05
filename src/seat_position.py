"""
seat_position.py — Yusuf sayım mantığı + arka_koltuk_2 zamansal destek
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


Box = Tuple[float, float, float, float, float]
RearCandidate = Dict[str, float]


def _merkez_x(box: Box) -> float:
    return (box[0] + box[2]) / 2.0


def _alan(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _x_norm(box: Box, frame_w: int) -> float:
    return _merkez_x(box) / max(1.0, float(frame_w))


def deduplicate_face_boxes(
    boxes: List[Box],
    frame_w: int,
    x_distance: float = 0.10,
) -> List[Box]:
    """
    Aynı karede aynı kişiye ait yakın x-konumlu kutuları tekilleştirir.
    Confidence değeri yüksek kutu korunur.
    """
    kept: List[Box] = []

    for box in sorted(boxes, key=lambda item: item[4], reverse=True):
        box_x = _x_norm(box, frame_w)

        if any(
            abs(box_x - _x_norm(existing, frame_w)) < x_distance
            for existing in kept
        ):
            continue

        kept.append(box)

    return kept


def _split_front_rear(
    boxes: List[Box],
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
):
    n = len(boxes)
    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]

    max_alan = max(alanlar) if alanlar and max(alanlar) > 0 else 1.0

    on_idx = [
        i
        for i in idx
        if alanlar[i] >= on_arka_oran * max_alan
    ]
    arka_idx = [i for i in idx if i not in on_idx]

    if len(on_idx) > 2:
        on_sirali = sorted(
            on_idx,
            key=lambda i: alanlar[i],
            reverse=True,
        )
        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    surucu_idx = None

    if on_idx:
        if direksiyon_tarafi == "sag":
            surucu_idx = max(
                on_idx,
                key=lambda i: merkezler[i],
            )
        else:
            surucu_idx = min(
                on_idx,
                key=lambda i: merkezler[i],
            )

    return on_idx, arka_idx, surucu_idx


def assign_seats(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> List[str]:
    """
    Yusuf'un kare-bazlı sayım mantığı.

    - on_koltuk: sürücü dışında ön yolcu var
    - arka_koltuk_1: arkada bir yolcu var
    - arka_koltuk_2: arkada iki yolcu var
    """
    if not boxes:
        return []

    on_idx, arka_idx, surucu_idx = _split_front_rear(
        boxes=boxes,
        direksiyon_tarafi=direksiyon_tarafi,
        on_arka_oran=on_arka_oran,
    )

    labels: List[str] = []

    on_yolcu_sayisi = len(
        [i for i in on_idx if i != surucu_idx]
    )

    if on_yolcu_sayisi >= 1:
        labels.append("on_koltuk")

    arka_sayisi = min(len(arka_idx), 2)

    if arka_sayisi == 1:
        labels.append("arka_koltuk_1")
    elif arka_sayisi >= 2:
        labels.append("arka_koltuk_2")

    return labels


def surucu_conf(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> Optional[float]:
    """Yusuf'un sürücü seçim mantığını korur."""
    if not boxes:
        return None

    _, _, surucu_idx = _split_front_rear(
        boxes=boxes,
        direksiyon_tarafi=direksiyon_tarafi,
        on_arka_oran=on_arka_oran,
    )

    if surucu_idx is None:
        return None

    return float(boxes[surucu_idx][4])


def extract_rear_candidates(
    boxes: List[Box],
    frame_w: int,
    frame_h: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
    single_rear_area_ratio: float = 0.02,
    dedup_x_distance: float = 0.10,
) -> List[RearCandidate]:
    """
    Zamansal takip için arka yüz adaylarını çıkarır.

    Düşük confidence kutular burada kullanılabilir; fakat doğrudan etiket
    üretmezler. Tracker içinde tekrar/konum doğrulamasından geçerler.
    """
    if not boxes:
        return []

    unique_boxes = deduplicate_face_boxes(
        boxes=boxes,
        frame_w=frame_w,
        x_distance=dedup_x_distance,
    )

    if not unique_boxes:
        return []

    if len(unique_boxes) == 1:
        box = unique_boxes[0]
        frame_area = max(1.0, float(frame_w) * float(frame_h))
        area_ratio = _alan(box) / frame_area

        if area_ratio >= single_rear_area_ratio:
            return []

        rear_boxes = [box]
    else:
        frame_area = max(1.0, float(frame_w) * float(frame_h))
        area_ratios = [
            _alan(box) / frame_area
            for box in unique_boxes
        ]

        # Bütün yüzler mutlak olarak küçükse sürücü görünmemiş olabilir.
        # Bu durumda yüzleri ön sıra diye zorlamak yerine arka aday say.
        if max(area_ratios) < single_rear_area_ratio:
            rear_boxes = unique_boxes
        else:
            _, rear_idx, _ = _split_front_rear(
                boxes=unique_boxes,
                direksiyon_tarafi=direksiyon_tarafi,
                on_arka_oran=on_arka_oran,
            )
            rear_boxes = [unique_boxes[i] for i in rear_idx]

    candidates = [
        {
            "x_norm": float(_x_norm(box, frame_w)),
            "confidence": float(box[4]),
            "area_ratio": float(
                _alan(box)
                / max(1.0, float(frame_w) * float(frame_h))
            ),
        }
        for box in rear_boxes
    ]

    candidates.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    return candidates


@dataclass
class _RearTrack:
    track_id: int
    x_norm: float
    first_seen: float
    last_seen: float
    max_conf: float
    hits: Deque[Tuple[float, float, float]] = field(
        default_factory=deque
    )
    confirmed: bool = False


class RearSeatTwoPassengerTracker:
    """
    Yusuf'un kararına yalnızca arka_koltuk_2 desteği verir.

    Bu sınıf arka_koltuk_1 üretmez. Böylece Yusuf'un yüksek genel
    performansı korunurken farklı karelerde görülen ikinci yolcu aranır.
    """

    def __init__(
        self,
        min_conf: float = 0.10,
        normal_conf: float = 0.25,
        repeat_peak_conf: float = 0.15,
        min_hits: int = 2,
        hit_window: float = 1.5,
        pending_memory_seconds: float = 3.0,
        confirmed_memory_seconds: float = 5.0,
        match_distance: float = 0.15,
        separate_distance: float = 0.25,
        strong_single_conf: float = 0.65,
        smoothing: float = 0.35,
        max_tracks: int = 6,
    ):
        self.min_conf = min_conf
        self.normal_conf = normal_conf
        self.repeat_peak_conf = repeat_peak_conf
        self.min_hits = min_hits
        self.hit_window = hit_window
        self.pending_memory_seconds = pending_memory_seconds
        self.confirmed_memory_seconds = confirmed_memory_seconds
        self.match_distance = match_distance
        self.separate_distance = separate_distance
        self.strong_single_conf = strong_single_conf
        self.smoothing = smoothing
        self.max_tracks = max_tracks

        self._tracks: List[_RearTrack] = []
        self._next_track_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def _prune_hits(self, track: _RearTrack, t: float) -> None:
        while (
            track.hits
            and t - track.hits[0][0] > self.hit_window
        ):
            track.hits.popleft()

    def _remove_expired(self, t: float) -> None:
        kept: List[_RearTrack] = []

        for track in self._tracks:
            age = t - track.last_seen
            limit = (
                self.confirmed_memory_seconds
                if track.confirmed
                else self.pending_memory_seconds
            )

            if age <= limit:
                self._prune_hits(track, t)
                kept.append(track)

        self._tracks = kept

    def _create_track(
        self,
        t: float,
        x_norm: float,
        confidence: float,
    ) -> None:
        if len(self._tracks) >= self.max_tracks:
            unconfirmed = [
                track
                for track in self._tracks
                if not track.confirmed
            ]

            if unconfirmed:
                weakest = min(
                    unconfirmed,
                    key=lambda track: (
                        track.max_conf,
                        track.last_seen,
                    ),
                )
                self._tracks.remove(weakest)
            else:
                return

        track = _RearTrack(
            track_id=self._next_track_id,
            x_norm=x_norm,
            first_seen=t,
            last_seen=t,
            max_conf=confidence,
        )
        track.hits.append((t, x_norm, confidence))

        self._next_track_id += 1
        self._tracks.append(track)

    def _update_track(
        self,
        track: _RearTrack,
        t: float,
        x_norm: float,
        confidence: float,
    ) -> None:
        track.x_norm = (
            (1.0 - self.smoothing) * track.x_norm
            + self.smoothing * x_norm
        )
        track.last_seen = t
        track.max_conf = max(track.max_conf, confidence)
        track.hits.append((t, x_norm, confidence))
        self._prune_hits(track, t)

        if (
            not track.confirmed
            and len(track.hits) >= self.min_hits
            and track.max_conf >= self.repeat_peak_conf
        ):
            track.confirmed = True

    def _match_candidates(
        self,
        candidates: List[RearCandidate],
    ):
        pairs = []

        for candidate_index, candidate in enumerate(candidates):
            for track_index, track in enumerate(self._tracks):
                distance = abs(
                    float(candidate["x_norm"]) - track.x_norm
                )

                if distance <= self.match_distance:
                    pairs.append(
                        (
                            distance,
                            candidate_index,
                            track_index,
                        )
                    )

        pairs.sort(key=lambda item: item[0])

        candidate_to_track = {}
        used_tracks = set()

        for _, candidate_index, track_index in pairs:
            if candidate_index in candidate_to_track:
                continue

            if track_index in used_tracks:
                continue

            candidate_to_track[candidate_index] = track_index
            used_tracks.add(track_index)

        unmatched = [
            index
            for index in range(len(candidates))
            if index not in candidate_to_track
        ]

        return candidate_to_track, unmatched

    def _promote_pair_evidence(self, t: float) -> None:
        """
        İki uzak izden en az biri güçlü, diğeri normal confidence ise
        farklı karelerde görülmüş olsalar da iki yolcu olarak doğrular.
        """
        recent = [
            track
            for track in self._tracks
            if t - track.last_seen <= self.pending_memory_seconds
        ]

        for first_index in range(len(recent)):
            for second_index in range(first_index + 1, len(recent)):
                first = recent[first_index]
                second = recent[second_index]

                if (
                    abs(first.x_norm - second.x_norm)
                    < self.separate_distance
                ):
                    continue

                confidences = sorted(
                    [first.max_conf, second.max_conf],
                    reverse=True,
                )

                if (
                    confidences[0] >= self.strong_single_conf
                    and confidences[1] >= self.normal_conf
                ):
                    first.confirmed = True
                    second.confirmed = True

    def _active_pair(
        self,
        t: float,
    ) -> Tuple[bool, Optional[float]]:
        active = [
            track
            for track in self._tracks
            if (
                track.confirmed
                and t - track.last_seen
                <= self.confirmed_memory_seconds
            )
        ]

        best_pair = None

        for first_index in range(len(active)):
            for second_index in range(first_index + 1, len(active)):
                first = active[first_index]
                second = active[second_index]
                distance = abs(first.x_norm - second.x_norm)

                if distance < self.separate_distance:
                    continue

                pair_conf = min(
                    first.max_conf,
                    second.max_conf,
                )

                score = (pair_conf, distance)

                if best_pair is None or score > best_pair[0]:
                    best_pair = (
                        score,
                        first,
                        second,
                    )

        if best_pair is None:
            return False, None

        return True, float(best_pair[0][0])

    def update(
        self,
        t: float,
        rear_candidates: List[RearCandidate],
    ) -> Tuple[bool, Optional[float]]:
        self._remove_expired(t)

        candidates = [
            {
                "x_norm": float(candidate["x_norm"]),
                "confidence": float(candidate["confidence"]),
            }
            for candidate in rear_candidates
            if float(candidate["confidence"]) >= self.min_conf
        ]

        candidates.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        candidate_to_track, unmatched = self._match_candidates(
            candidates
        )

        for candidate_index, track_index in candidate_to_track.items():
            candidate = candidates[candidate_index]
            self._update_track(
                track=self._tracks[track_index],
                t=t,
                x_norm=candidate["x_norm"],
                confidence=candidate["confidence"],
            )

        for candidate_index in unmatched:
            candidate = candidates[candidate_index]
            self._create_track(
                t=t,
                x_norm=candidate["x_norm"],
                confidence=candidate["confidence"],
            )

        self._promote_pair_evidence(t)

        return self._active_pair(t)

    def debug_state(self, t: float):
        return [
            {
                "id": track.track_id,
                "x": round(track.x_norm, 3),
                "hits": len(track.hits),
                "conf": round(track.max_conf, 3),
                "confirmed": track.confirmed,
                "age": round(t - track.last_seen, 2),
            }
            for track in self._tracks
        ]


if __name__ == "__main__":
    tracker = RearSeatTwoPassengerTracker()

    test_steps = [
        (
            1.00,
            [
                {"x_norm": 0.40, "confidence": 0.70},
                {"x_norm": 0.47, "confidence": 0.20},
            ],
        ),
        (
            1.24,
            [{"x_norm": 0.42, "confidence": 0.22}],
        ),
        (
            2.00,
            [{"x_norm": 0.76, "confidence": 0.73}],
        ),
    ]

    for t, candidates in test_steps:
        is_two, confidence = tracker.update(t, candidates)
        print(
            f"{t:.2f} | two={is_two} | "
            f"conf={confidence} | "
            f"tracks={tracker.debug_state(t)}"
        )
