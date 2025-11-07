
# deploy/export_onnx.py
import torch, yaml
from src.models.hybrid_vit import HybridViT

def export(cfg_path='config.yaml', weights='results/best_model.pth', out='results/model.onnx'):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg['model']
    model = HybridViT(backbone_out_channels=256, patch_size=1, embed_dim=model_cfg['embed_dim'],
                      num_heads=model_cfg['num_heads'], depth=model_cfg['depth'], num_classes=model_cfg['num_classes'])
    model.load_state_dict(torch.load(weights, map_location='cpu'))
    model.eval()
    dummy = torch.randn(1,3, model_cfg['img_size'], model_cfg['img_size'])
    torch.onnx.export(model, dummy, out, opset_version=13, input_names=['input'], output_names=['logits','boxes'])
    print('Exported to', out)

if __name__ == '__main__':
    export()
