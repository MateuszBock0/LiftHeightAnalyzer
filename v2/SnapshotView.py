import cv2
import numpy as np

def snapshot(image,scale,geo,row,i,n,j,name="Measurement snapshot"):
    h,w=image.shape[:2]; factor=1.5; H,W=round(h*factor),round(w*factor); margin=180; side=660
    canvas=np.full((H,margin+W+side,3),24,np.uint8); canvas[:,margin:margin+W]=cv2.resize(image,(W,H),interpolation=cv2.INTER_CUBIC)
    def text(s,x,y,size=1.05,c=(245,245,245),th=2): cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,th,cv2.LINE_AA)
    for q in scale:
        v=q['value']; y=round(q['left_y']*factor/2)
        if 30<y<H-10:
            c=(255,220,100); text(f'{v:g} mm',12,y+10,1.05,c,2); cv2.line(canvas,(140,y),(margin,y),c,3,cv2.LINE_AA)
    x=margin+W+30; valid=bool(row['height_final_measured_mm']); green=(70,240,80); orange=(0,165,255)
    text(f'STEP {j:02d} / 10',x,75,1.35); text(name,x,130,.85)
    text('TIME',x,235,.9); text(f"{float(row['time_s']):.3f} s",x,315,2.0)
    text('CAPILLARY RISE',x,425,.9); text(f"{float(row['height_final_measured_mm']):.3f} mm" if valid else 'UNRESOLVED',x,510,1.8 if valid else 1.3,green if valid else orange,3)
    text(f"Frame {i} / {n-1}",x,590); text(row['status'],x,650,.95,green if valid else orange)
    text('ANNOTATIONS',x,790,1.2)
    legend=[('Ruler boundaries',(255,160,50)),('Calibration lines',(255,220,100)),('Zero reference',(50,60,255)),('Wick edges',(40,220,255)),('Estimated outer edges' if geo.get('outer_lines') else 'Outer edges unavailable',(220,80,240)),('Centreline',(235,235,235)),('Final front / initial zero',green),('Unresolved: no front',orange)]
    for k,(label,c) in enumerate(legend):
        y=870+k*85; cv2.line(canvas,(x,y-10),(x+65,y-10),c,5,cv2.LINE_AA); text(label,x+85,y,.95,c)
    text('Frozen reference geometry',x,1650,.95); text(geo['selected']['method'],x,1710,1.05); text('Not independently validated',x,1790,.85)
    text('Source: diagnostic rendering',x,1900,.85); text('Enlarged for inspection',x,1950,.85)
    return canvas
