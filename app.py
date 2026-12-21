import os
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import gradio as gr
from PIL import Image, UnidentifiedImageError

from src.class_names import CLASS_NAMES
from src.inference import SignPredictor
from src.app_interface import HTML, CSS, JS

predictor = SignPredictor()
ROOT = Path(__file__).resolve().parent
policy = json.loads((ROOT / 'models/confidence_policy.json').read_text(encoding='utf-8'))
if hashlib.sha256((ROOT / 'models/cnn_plain.pt').read_bytes()).hexdigest() != policy['model_sha256']:
    raise RuntimeError('Модель изменена: требуется повторный подбор порога предупреждения.')
CONFIDENCE_THRESHOLD = float(policy['threshold'])


def recognize_image(request):
    if not isinstance(request, dict):
        return {'error': 'Не удалось получить изображение.'}
    data_url = request.get('data_url')
    if not isinstance(data_url, str) or not data_url.startswith('data:') or ';base64,' not in data_url[:100]:
        return {'error': 'Не удалось получить изображение.'}
    if len(data_url) > 28000000:
        return {'error': 'Изображение слишком большое. Используйте файл меньше 20 МБ.'}
    try:
        raw = base64.b64decode(data_url.split(',', 1)[1], validate=True)
        if len(raw) > 20*1024*1024:
            return {'error': 'Изображение больше 20 МБ.'}
        with Image.open(BytesIO(raw)) as image:
            if image.format not in {'PNG', 'JPEG', 'WEBP', 'BMP'}:
                return {'error': 'Поддерживаются PNG, JPEG, WEBP и BMP.'}
            if min(image.size) < 10 or image.width*image.height > 25000000:
                return {'error': 'Изображение должно быть от 10 пикселей по каждой стороне и не больше 25 мегапикселей.'}
            image.load()
            class_id, confidence = predictor.predict(image)
        low = confidence < CONFIDENCE_THRESHOLD
        return {'name': CLASS_NAMES[class_id], 'class_id': class_id,
                'score': f'{confidence:.1%}', 'confidence': confidence,
                'low_confidence': low,
                'warning': ('Низкая уверенность: не удалось надёжно распознать знак. Используйте более чёткое изображение одного знака целиком.' if low else '')}
    except (ValueError, UnidentifiedImageError, OSError):
        return {'error': 'Не удалось прочитать изображение. Выберите другую фотографию.'}
    except Exception as error:
        print(f'Ошибка распознавания: {error}')
        return {'error': 'Не удалось выполнить распознавание. Попробуйте ещё раз.'}


with gr.Blocks() as demo:
    gr.HTML(html_template=HTML, css_template=CSS, js_on_load=JS,
            server_functions=[recognize_image])

if __name__ == '__main__':
    demo.launch(server_name='127.0.0.1', share=False, inbrowser=True)
