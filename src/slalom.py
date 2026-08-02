"""
SlalomAnalyzer -
Mantik:
  1) Aracin bbox merkez-x'ini zaman boyunca topla (pipeline yapar).
  2) Aracin sahnede ilerlemesinden kaynaklanan genel KAYMAYI cikar (detrend, polyfit).
  3) Kalan salinimi arac GENISLIGINE bolerek normalize et (perspektif bagimsiz).
  4) Yeterli genlikte ve sayida saga-sola yon degisimi varsa -> slalom event uretir.


"""
import numpy as np
from src.common import Observation


class SlalomAnalyzer:
    def __init__(self, min_points=8, amp_thresh=0.35, min_reversals=3,
                 poly_degree=2, smooth_win=3):
        self.min_points = min_points        # en az kac kare gozlem gerekli
        self.amp_thresh = amp_thresh        # arac-genisligi biriminde min salinim genligi
        self.min_reversals = min_reversals  # min anlamli yon degisimi (3 ~ 1.5 tur)
        self.poly_degree = poly_degree      # kayma (traversal) icin polinom derecesi
        self.smooth_win = smooth_win        # jitter yumusatma penceresi

    def analyze(self, traj):
        """traj: [(t, center_x, box_width), ...]  -> List[Observation]"""
        if len(traj) < self.min_points:
            return []

        traj = sorted(traj, key=lambda r: r[0])
        ts = np.array([r[0] for r in traj], dtype=float)
        xs = np.array([r[1] for r in traj], dtype=float)
        ws = np.array([r[2] for r in traj], dtype=float)

        med_w = float(np.median(ws))
        if med_w <= 1:
            return []

        # 2) traversal kaymasini cikar
        deg = int(min(self.poly_degree, len(ts) - 1))
        trend = np.polyval(np.polyfit(ts, xs, deg), ts)
        resid = (xs - trend) / med_w            # 3) arac-genisligi biriminde

        # jitter yumusatma
        if self.smooth_win > 1 and len(resid) >= self.smooth_win:
            k = np.ones(self.smooth_win) / self.smooth_win
            resid = np.convolve(resid, k, mode="same")

        # 4) alternatif (tepe/cukur) anlamli yon degisimlerini say
        extrema = []
        for i in range(1, len(resid) - 1):
            if resid[i] >= resid[i - 1] and resid[i] > resid[i + 1]:
                extrema.append((resid[i], +1))      # tepe
            elif resid[i] <= resid[i - 1] and resid[i] < resid[i + 1]:
                extrema.append((resid[i], -1))      # cukur

        reversals, amps, last = 0, [], None
        for val, sign in extrema:
            if last is None:
                last = (val, sign)
                continue
            if sign != last[1] and abs(val - last[0]) >= self.amp_thresh:
                reversals += 1
                amps.append(abs(val - last[0]))
                last = (val, sign)
            elif sign == last[1]:
                if (sign > 0 and val > last[0]) or (sign < 0 and val < last[0]):
                    last = (val, sign)

        if reversals < self.min_reversals:
            return []

        mean_amp = float(np.mean(amps)) if amps else 0.0
        conf = min(1.0, 0.4 + 0.1 * reversals + 0.5 * min(mean_amp, 1.0))
        t_event = float(ts[int(np.argmax(np.abs(resid)))])

        return [Observation(kind="event", key="sofor_eylemi", value="slalom",
                            confidence=round(conf, 3), t=round(t_event, 2))]
