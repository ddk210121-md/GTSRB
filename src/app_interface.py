HTML = '''
<div class="sign-app">
  <h1>Распознавание дорожных знаков</h1>
  <p>Загрузите изображение одного дорожного знака. Приложение определяет класс знака.</p>
  <label class="upload">Выбрать изображение<input type="file" accept="image/png,image/jpeg,image/webp,image/bmp" /></label>
  <div class="columns">
    <section><h2>Загруженное изображение</h2>
      <div class="preview-wrap"><img class="preview" alt="Загруженное изображение дорожного знака" hidden /><p class="empty">Изображение ещё не выбрано</p></div>
      <p class="dimensions"></p>
      <p class="hint">Изображение передаётся модели целиком. Увеличение предпросмотра не изменяет исходные пиксели.</p>
    </section>
    <section><h2>Результат распознавания</h2>
      <h3 class="prediction"></h3><p class="score"></p>
      <p class="message" role="status" aria-live="polite">Загрузите изображение и нажмите «Распознать знак».</p>
    </section>
  </div>
  <button class="recognize" type="button" disabled>Распознать знак</button>
  <p class="note">Учебный прототип для 43 классов GTSRB. Оценка модели не гарантирует правильность ответа. Неизвестный знак или изображение без знака могут получить ошибочный ответ даже при высокой оценке.</p>
</div>
'''

CSS = '''
.sign-app {max-width:1200px;margin:auto;color:var(--body-text-color);font-family:inherit}
.sign-app h1 {font-size:30px;font-weight:700;margin:8px 0 16px}
.sign-app h2 {font-size:18px;font-weight:600;margin:0 0 12px}
.prediction {font-size:23px;font-weight:600;line-height:1.4;margin:16px 0}
.sign-app p {line-height:1.55;margin:10px 0}
.columns {display:grid;grid-template-columns:1.2fr 1fr;gap:24px;margin:20px 0}
section {background:var(--block-background-fill);border:1px solid var(--border-color-primary);border-radius:12px;padding:18px;min-width:0}
.upload,.recognize {cursor:pointer;border-radius:8px;font-weight:600;padding:11px 18px;display:inline-block}
.upload {background:#dc2626;background-image:none;color:#fff;margin-top:12px}
input[type=file] {display:none}
.recognize {background:#dc2626;background-image:none;color:white;width:100%;border:0;font-size:17px}
button:disabled {opacity:.45;cursor:default}
.preview-wrap {height:350px;display:flex;align-items:center;justify-content:center;background:#17191e;border-radius:8px;overflow:hidden}
.preview {width:100%;height:100%;object-fit:contain}
.empty {color:#b4bac4;padding:20px}
.hint,.note,.dimensions {font-size:13px;opacity:.8}
.message.error {color:#ef6464}
.message.warning {color:#fbbf24;font-weight:600}
[hidden] {display:none!important}
@media(max-width:750px){.columns{grid-template-columns:1fr}.preview-wrap{height:280px}}
'''

JS = r'''
const root=element;
const input=root.querySelector('input[type=file]');
const button=root.querySelector('.recognize'),preview=root.querySelector('.preview');
const prediction=root.querySelector('.prediction'),score=root.querySelector('.score');
const message=root.querySelector('.message'),dimensions=root.querySelector('.dimensions');
let originalData=null,revision=0,busy=false;
function showError(text){message.textContent=text;message.classList.add('error');}
input.addEventListener('change',()=>{
  const token=++revision;
  originalData=null;button.disabled=true;preview.hidden=true;preview.removeAttribute('src');
  root.querySelector('.empty').hidden=false;
  prediction.textContent='';score.textContent='';message.textContent='';dimensions.textContent='';
  message.classList.remove('error','warning');
  const file=input.files[0];if(!file)return;
  if(file.size>20*1024*1024){showError('Файл больше 20 МБ. Выберите меньшее изображение.');return;}
  const reader=new FileReader();
  reader.onload=()=>{
    if(token!==revision)return;
    const image=new Image();
    image.onload=()=>{
      if(token!==revision)return;
      if(Math.min(image.naturalWidth,image.naturalHeight)<10||image.naturalWidth*image.naturalHeight>25000000){showError('Изображение должно быть от 10 пикселей по каждой стороне и не больше 25 мегапикселей.');return;}
      originalData=reader.result;preview.src=reader.result;preview.hidden=false;
      root.querySelector('.empty').hidden=true;
      dimensions.textContent=`Исходный размер: ${image.naturalWidth} × ${image.naturalHeight} пикселей`;
      message.textContent='Изображение загружено. Нажмите «Распознать знак».';button.disabled=busy;
    };
    image.onerror=()=>{if(token===revision)showError('Не удалось открыть файл. Выберите корректное изображение.');};
    image.src=reader.result;
  };
  reader.onerror=()=>{if(token===revision)showError('Не удалось прочитать файл.');};
  reader.readAsDataURL(file);
});
button.addEventListener('click',async()=>{
  if(!originalData||busy)return;
  busy=true;button.disabled=true;const token=revision;
  prediction.textContent='';score.textContent='';message.classList.remove('error','warning');
  message.textContent='Распознаём…';
  try{
    const answer=await server.recognize_image({data_url:originalData});
    if(token!==revision)return;
    if(answer.error)throw new Error(answer.error);
    prediction.textContent=(answer.low_confidence?'Возможный вариант: ':'')+answer.name;
    score.textContent=`Класс GTSRB: ${answer.class_id} · Оценка модели: ${answer.score}`;
    message.classList.toggle('warning',answer.low_confidence);
    message.textContent=answer.warning||'Распознано загруженное изображение целиком.';
  }catch(error){if(token===revision)showError(error.message||'Ошибка распознавания. Попробуйте ещё раз.');}
  finally{busy=false;button.disabled=!originalData;}
});
'''
