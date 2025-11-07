
# demo/gradio_app.py
import gradio as gr
import cv2, yaml, torch, numpy as np
from src.inference.detect import load_model, infer_image
from src.inference.track import run_tracking_on_video

cfg_path = 'config.yaml'
model_weights = 'results/best_model.pth'

def detect_image(img):
    model, cfg = load_model(cfg_path, model_weights, device='cpu')
    dets = infer_image(model, cfg, img[:, :, ::-1])  # expects BGR in infer_image
    # draw boxes
    H,W = img.shape[:2]
    out = img.copy()
    for cx,cy,w,h,sc in dets:
        x1 = int((cx-w/2)*W); y1 = int((cy-h/2)*H)
        x2 = int((cx+w/2)*W); y2 = int((cy+h/2)*H)
        cv2.rectangle(out, (x1,y1),(x2,y2),(0,255,0),2)
    return out[:, :, ::-1]

demo = gr.Interface(fn=detect_image, inputs=gr.Image(type='numpy'), outputs=gr.Image(type='numpy'), 
                    title='HybridViT Ball Detector', description='Upload an image to detect ball.')
if __name__ == '__main__':
    demo.launch()
