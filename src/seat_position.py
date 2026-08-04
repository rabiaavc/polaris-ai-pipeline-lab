"""
seat_position.py — x-konumu tabanlı zamansal arka yolcu sayımı
================================================================

Yarışma etiketleri:
  - on_koltuk     = sürücü dışında ön yolcu var
  - arka_koltuk_1 = arka koltukta 1 yolcu var
  - arka_koltuk_2 = arka koltukta 2 yolcu var

Arka yolcuların aynı karede birlikte görünmesi gerekmez.
Her arka yüz için normalize edilmiş yatay merkez (x / frame_w) çıkarılır.
Bu merkezler zaman içinde en fazla iki kişi iziyle eşleştirilir.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


Box = Tuple[float, float, float, float, float]
RearCandidate = Dict[str, float]


def _merkez_x(box: Box) -> float:
    return (box[0] + box[2]) / 2.0


def _alan(box: Box) -> float:
    genislik = max(0.0, box[2] - box[0])
    yukseklik = max(0.0, box[3] - box[1])
    return genislik * yukseklik


def _rear_candidate(box: Box, frame_w: int) -> RearCandidate:
    frame_w_safe = max(1.0, float(frame_w))
    x_px = _merkez_x(box)

    return {
        "x_px": float(x_px),
        "x_norm": float(x_px / frame_w_safe),
        "confidence": float(box[4]),
    }


def analyze_seats(
    boxes: List[Box],
    frame_w: int,
    frame_h: Optional[int] = None,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
    on_min_alan_orani: float = 0.02,
) -> Dict:
    """Bir karede ön yolcu, sürücü ve arka yüz adaylarını ayırır."""

    result = {
        "on_yolcu": False,
        "on_yolcu_conf": None,
        "arka_adaylari": [],
        "arka_kutu_sayisi": 0,
        "surucu_conf": None,
    }

    n = len(boxes)
    if n == 0:
        return result

    alanlar = [_alan(box) for box in boxes]
    merkezler = [_merkez_x(box) for box in boxes]

    # Tek yüz: mutlak alan oranı ile ön/arka adayı ayrımı.
    # Küçük yüz doğrudan yolcu etiketi üretmez; zaman izleyicisine aday olur.
    if n == 1 and frame_h is not None:
        goruntu_alani = max(1.0, float(frame_w) * float(frame_h))
        yuz_alan_orani = alanlar[0] / goruntu_alani

        if yuz_alan_orani < on_min_alan_orani:
            result["arka_adaylari"] = [_rear_candidate(boxes[0], frame_w)]
            result["arka_kutu_sayisi"] = 1
            return result

        result["surucu_conf"] = float(boxes[0][4])
        return result

    idx = list(range(n))
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    # Göreli olarak büyük yüzler ön, küçük yüzler arka kabul edilir.
    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    arka_idx = [i for i in idx if i not in on_idx]

    # Ön sırada en fazla sürücü ve bir ön yolcu bulunabilir.
    if len(on_idx) > 2:
        on_sirali = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)
        arka_idx += on_sirali[2:]
        on_idx = on_sirali[:2]

    surucu_idx = None
    if on_idx:
        if direksiyon_tarafi == "sag":
            surucu_idx = max(on_idx, key=lambda i: merkezler[i])
        else:
            surucu_idx = min(on_idx, key=lambda i: merkezler[i])

        result["surucu_conf"] = float(boxes[surucu_idx][4])

    on_yolcu_idx = [i for i in on_idx if i != surucu_idx]
    if on_yolcu_idx:
        result["on_yolcu"] = True
        result["on_yolcu_conf"] = max(float(boxes[i][4]) for i in on_yolcu_idx)

    result["arka_kutu_sayisi"] = len(arka_idx)
    result["arka_adaylari"] = [
        _rear_candidate(boxes[i], frame_w)
        for i in arka_idx
    ]

    return result


def assign_seats(
    boxes: List[Box],
    frame_w: int,
    direksiyon_tarafi: str = "sag",
    on_arka_oran: float = 0.55,
) -> List[str]:
    """Eski kare-bazlı çağrılarla uyumluluk için korunur."""

    seat_info = analyze_seats(
        boxes=boxes,
        frame_w=frame_w,
        frame_h=None,
        direksiyon_tarafi=direksiyon_tarafi,
        on_arka_oran=on_arka_oran,
    )

    labels: List[str] = []

    if seat_info["on_yolcu"]:
        labels.append("on_koltuk")

    arka_sayisi = min(int(seat_info["arka_kutu_sayisi"]), 2)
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
    """Kemer akışını değiştirmemek için mevcut sürücü seçimini korur."""

    n = len(boxes)
    if n == 0:
        return None

    idx = list(range(n))
    alanlar = [_alan(boxes[i]) for i in idx]
    merkezler = [_merkez_x(boxes[i]) for i in idx]
    max_alan = max(alanlar) if max(alanlar) > 0 else 1.0

    on_idx = [i for i in idx if alanlar[i] >= on_arka_oran * max_alan]
    if len(on_idx) > 2:
        on_idx = sorted(on_idx, key=lambda i: alanlar[i], reverse=True)[:2]

    if not on_idx:
        return None

    if direksiyon_tarafi == "sag":
        surucu_idx = max(on_idx, key=lambda i: merkezler[i])
    else:
        surucu_idx = min(on_idx, key=lambda i: merkezler[i])

    return float(boxes[surucu_idx][4])


@dataclass
class _RearTrack:
    track_id: int
    x_norm: float
    first_seen: float
    last_seen: float
    max_conf: float
    hits: Deque[Tuple[float, float, float]] = field(default_factory=deque)
    confirmed: bool = False
    confirmed_since: Optional[float] = None


class RearSeatTemporalCounter:
    """
    Normalize edilmiş x-konumuyla en fazla iki arka yolcu izi tutar.

    Temel kurallar:
      - Yakın x-konumları aynı kişi izine eklenir.
      - Bir iz normalde hit_window içinde min_hits ile doğrulanır.
      - Bir kişi doğrulanmışsa, ondan yeterince uzak ve güçlü tek tespit
        ikinci kişi için doğrulanabilir.
      - Doğrulanmış iz memory_seconds boyunca hatırlanır.
    """

    def __init__(
        self,
        min_hits: int = 2,
        hit_window: float = 1.5,
        memory_seconds: float = 5.0,
        single_wait_seconds: float = 1.5,
        min_conf: float = 0.25,
        match_distance: float = 0.18,
        separate_distance: float = 0.25,
        strong_single_conf: float = 0.65,
        max_tracks: int = 2,
        smoothing: float = 0.35,
    ):
        self.min_hits = min_hits
        self.hit_window = hit_window
        self.memory_seconds = memory_seconds
        self.single_wait_seconds = single_wait_seconds
        self.min_conf = min_conf
        self.match_distance = match_distance
        self.separate_distance = separate_distance
        self.strong_single_conf = strong_single_conf
        self.max_tracks = max_tracks
        self.smoothing = smoothing

        self._tracks: List[_RearTrack] = []
        self._next_track_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def _prune_hits(self, track: _RearTrack, t: float) -> None:
        while track.hits and t - track.hits[0][0] > self.hit_window:
            track.hits.popleft()

    def _remove_expired_tracks(self, t: float) -> None:
        kept: List[_RearTrack] = []

        for track in self._tracks:
            age = t - track.last_seen
            limit = self.memory_seconds if track.confirmed else self.hit_window
            if age <= limit:
                self._prune_hits(track, t)
                kept.append(track)

        self._tracks = kept

    def _create_track(self, t: float, x_norm: float, confidence: float) -> None:
        if len(self._tracks) >= self.max_tracks:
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

        if not track.confirmed and len(track.hits) >= self.min_hits:
            track.confirmed = True
            track.confirmed_since = track.hits[0][0]

    def _match_candidates(
        self,
        candidates: List[RearCandidate],
    ) -> Tuple[Dict[int, int], List[int]]:
        """Adayları mevcut izlere en yakın x mesafesiyle tekilleştirir."""

        pairs: List[Tuple[float, int, int]] = []

        for candidate_index, candidate in enumerate(candidates):
            x_norm = float(candidate["x_norm"])
            for track_index, track in enumerate(self._tracks):
                distance = abs(x_norm - track.x_norm)
                if distance <= self.match_distance:
                    pairs.append((distance, candidate_index, track_index))

        pairs.sort(key=lambda item: item[0])

        candidate_to_track: Dict[int, int] = {}
        used_tracks = set()

        for _, candidate_index, track_index in pairs:
            if candidate_index in candidate_to_track:
                continue
            if track_index in used_tracks:
                continue

            candidate_to_track[candidate_index] = track_index
            used_tracks.add(track_index)

        unmatched = [
            i for i in range(len(candidates))
            if i not in candidate_to_track
        ]

        return candidate_to_track, unmatched

    def _promote_strong_single_tracks(self, t: float) -> None:
        """Doğrulanmış bir izden uzak, güçlü tek tespiti ikinci kişi yapar."""

        confirmed_tracks = [track for track in self._tracks if track.confirmed]
        if not confirmed_tracks:
            return

        for track in self._tracks:
            if track.confirmed:
                continue
            if t - track.last_seen > self.hit_window:
                continue
            if track.max_conf < self.strong_single_conf:
                continue

            far_from_confirmed = any(
                abs(track.x_norm - confirmed.x_norm) >= self.separate_distance
                for confirmed in confirmed_tracks
            )

            if far_from_confirmed:
                track.confirmed = True
                track.confirmed_since = track.first_seen

    def _active_confirmed_tracks(self, t: float) -> List[_RearTrack]:
        active = [
            track
            for track in self._tracks
            if track.confirmed and t - track.last_seen <= self.memory_seconds
        ]

        if len(active) <= 1:
            return active

        # İki iz birbirine çok yakınsa aynı kişinin bölünmesi kabul edilir.
        active = sorted(active, key=lambda track: track.max_conf, reverse=True)
        first = active[0]
        second = active[1]

        if abs(first.x_norm - second.x_norm) < self.separate_distance:
            return [first]

        return [first, second]

    def update(
        self,
        t: float,
        rear_candidates: List[RearCandidate],
    ) -> Tuple[Optional[str], Optional[float]]:
        self._remove_expired_tracks(t)

        candidates = [
            {
                "x_norm": float(candidate["x_norm"]),
                "x_px": float(candidate.get("x_px", 0.0)),
                "confidence": float(candidate["confidence"]),
            }
            for candidate in rear_candidates
            if float(candidate["confidence"]) >= self.min_conf
        ]

        # Aynı karede en güvenli adaylar önce işlensin.
        candidates.sort(key=lambda item: item["confidence"], reverse=True)

        candidate_to_track, unmatched = self._match_candidates(candidates)

        # Eşleşen adaylarla mevcut izleri güncelle.
        for candidate_index, track_index in candidate_to_track.items():
            candidate = candidates[candidate_index]
            self._update_track(
                self._tracks[track_index],
                t=t,
                x_norm=candidate["x_norm"],
                confidence=candidate["confidence"],
            )

        # Eşleşmeyen adaylardan yeni kişi izleri oluştur.
        for candidate_index in unmatched:
            if len(self._tracks) >= self.max_tracks:
                break

            candidate = candidates[candidate_index]
            self._create_track(
                t=t,
                x_norm=candidate["x_norm"],
                confidence=candidate["confidence"],
            )

        # Bir iz 2 hit ile doğrulandıktan sonra uzaktaki güçlü tek izi de değerlendir.
        self._promote_strong_single_tracks(t)

        active = self._active_confirmed_tracks(t)

        if len(active) >= 2:
            confidence = min(track.max_conf for track in active)
            return "arka_koltuk_2", confidence

        if len(active) == 1:
            track = active[0]
            confirmed_since = track.confirmed_since

            if (
                confirmed_since is not None
                and t - confirmed_since >= self.single_wait_seconds
            ):
                return "arka_koltuk_1", track.max_conf

        return None, None

    def debug_state(self, t: float) -> List[Dict]:
        """Deney sırasında izlerin durumunu okunabilir biçimde döndürür."""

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
    counter = RearSeatTemporalCounter()

    # İlk kişi solda tek ve güçlü görülüyor.
    # İkinci kişi sağda iki kez görülüyor.
    # Sağ iz doğrulanınca uzaktaki güçlü sol iz de ikinci kişi olarak kabul edilir.
    test_sequence = [
        (5.00, [{"x_norm": 0.25, "x_px": 250.0, "confidence": 0.70}]),
        (5.50, []),
        (6.00, [{"x_norm": 0.75, "x_px": 750.0, "confidence": 0.72}]),
        (6.25, [{"x_norm": 0.73, "x_px": 730.0, "confidence": 0.78}]),
        (6.50, []),
    ]

    for t, candidates in test_sequence:
        label, confidence = counter.update(t, candidates)
        print(
            f"{t:>5.2f} | {str(candidates):<62} | "
            f"{label} | {confidence} | {counter.debug_state(t)}"
        )
