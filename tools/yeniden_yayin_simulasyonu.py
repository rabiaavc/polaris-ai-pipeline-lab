import json, sys
sys.path.insert(0,'.')
from evaluate import match, prf

gt=json.load(open('faz2_gt.json'))
gts=gt['tespitler']
gt_yolcu=[g for g in gts if g['kategori']=='yolcular']

# Senaryo: model durumu MÜKEMMEL biliyor (aydınlık final varsayımı)
# arka=2  0..80 ve 92..114 ; arka=1  80..92 ; on_koltuk 96..101
def state(t):
    lab=[]
    if 80.0 <= t < 92.0: lab.append('arka_koltuk_1')
    else: lab.append('arka_koltuk_2')
    if 96.0 <= t <= 101.0: lab.append('on_koltuk')
    return lab

print(f"{'strateji':28s} {'tahmin':>6s} {'TP':>3s} {'FP':>3s} {'FN':>3s}  {'P':>5s} {'R':>5s} {'F1':>5s}")
print('-'*70)
# mevcut davranış: sürekli gözlem -> tek grup -> tek tespit
cur=[{'zaman_saniye':0.25,'kategori':'yolcular','etiket':'arka_koltuk_2'},
     {'zaman_saniye':80.0,'kategori':'yolcular','etiket':'arka_koltuk_1'},
     {'zaman_saniye':96.0,'kategori':'yolcular','etiket':'on_koltuk'}]
c,fp,fn=match(cur,gt_yolcu); P,R,F=prf(len(c),len(fp),len(fn))
print(f"{'MEVCUT (tek grup)':28s} {len(cur):6d} {len(c):3d} {len(fp):3d} {len(fn):3d}  {P:.3f} {R:.3f} {F:.3f}")

for period in [2.0,3.0,3.5,4.0,5.0,6.0,8.0,9.0]:
    preds=[]
    t=0.25
    while t<=114.0:
        for lab in state(t):
            preds.append({'zaman_saniye':round(t,2),'kategori':'yolcular','etiket':lab})
        t+=period
    c,fp,fn=match(preds,gt_yolcu); P,R,F=prf(len(c),len(fp),len(fn))
    print(f"{'YENIDEN-YAYIN her '+str(period)+'s':28s} {len(preds):6d} {len(c):3d} {len(fp):3d} {len(fn):3d}  {P:.3f} {R:.3f} {F:.3f}")
