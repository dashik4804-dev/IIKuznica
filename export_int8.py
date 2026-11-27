"""Однократная конвертация на ноутбуке, не на слабом сервере."""
from pathlib import Path
import gc
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from onnxruntime.quantization import quantize_dynamic, QuantType

root = Path(__file__).resolve().parent / 'models' / 'bge-reranker-v2-m3'
out = root / 'onnx-int8'
out.mkdir(parents=True, exist_ok=True)
fp = out / 'model.fp32.onnx'
quant = out / 'model.int8.onnx'
class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model
    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

def main():
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(root), local_files_only=True, attn_implementation='eager').float().eval()
    sample = tokenizer('Вопрос', 'Фрагмент регламента', return_tensors='pt')
    with torch.no_grad():
        torch.onnx.export(Wrapper(model), (sample['input_ids'], sample['attention_mask']), str(fp),
                          input_names=['input_ids','attention_mask'], output_names=['logits'],
                          dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},'logits':{0:'batch'}},
                          opset_version=17, dynamo=False, external_data=True)
    del model
    gc.collect()
    quantize_dynamic(str(fp), str(quant), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul','Gather'], use_external_data_format=True, extra_options={'MatMulConstBOnly':True})
    import onnxruntime as ort
    session = ort.InferenceSession(str(quant), providers=['CPUExecutionProvider'])
    print('Проверка INT8:', session.run(['logits'], {k:sample[k].numpy() for k in ['input_ids','attention_mask']}))
    print('Готово:', quant)
    print('Сохраните также внешние файлы весов INT8, если они созданы.')
if __name__ == '__main__':
    main()
