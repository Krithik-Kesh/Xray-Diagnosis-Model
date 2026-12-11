/* The browser handles previews only; the Python server performs model inference. */
const $ = (id) => document.getElementById(id);
const labels = { normal: 'Normal', pneumonia: 'Pneumonia', tuberculosis: 'Tuberculosis' };
let selected = null;
let previewUrl = null;
let ready = false;
let busy = false;

function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}

function resetResult() {
  $('result').hidden = true;
  $('empty-result').hidden = false;
  $('result-status').textContent = 'Awaiting prediction';
}

function selectFile(file) {
  if (busy || !file) return;
  if (!['image/png', 'image/jpeg'].includes(file.type)) {
    showError('Choose a PNG or JPEG image.');
    return;
  }
  if (file.size > 12 * 1024 * 1024 || !file.size) {
    showError('Choose an image smaller than 12 MB.');
    return;
  }
  // Release the previous browser blob when changing images.
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  selected = file;
  previewUrl = URL.createObjectURL(file);
  $('preview').src = previewUrl;
  $('preview').hidden = false;
  $('upload-prompt').hidden = true;
  $('drop-zone').classList.add('has-image');
  $('file-name').textContent = file.name;
  $('file-meta').textContent = `${(file.size / 1024).toFixed(0)} KB · Processed locally`;
  $('file-kind').textContent = file.type === 'image/png' ? 'PNG' : 'JPEG';
  $('clear').hidden = false;
  $('analyze').disabled = !ready;
  showError('');
  resetResult();
}

$('choose').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', (event) => selectFile(event.target.files[0]));
$('clear').addEventListener('click', () => {
  if (busy) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  selected = null;
  $('file').value = '';
  $('preview').removeAttribute('src');
  $('preview').hidden = true;
  $('upload-prompt').hidden = false;
  $('drop-zone').classList.remove('has-image');
  $('file-name').textContent = 'No image selected';
  $('file-meta').textContent = 'Your image stays on this computer.';
  $('file-kind').textContent = 'PNG or JPEG';
  $('clear').hidden = true;
  $('analyze').disabled = true;
  resetResult();
  $('result-status').textContent = 'Awaiting image';
  showError('');
});

for (const event of ['dragenter', 'dragover']) {
  $('drop-zone').addEventListener(event, (e) => {
    e.preventDefault();
    if (!busy) $('drop-zone').classList.add('drag-over');
  });
}
for (const event of ['dragleave', 'drop']) {
  $('drop-zone').addEventListener(event, (e) => {
    e.preventDefault();
    $('drop-zone').classList.remove('drag-over');
    if (event === 'drop') selectFile(e.dataTransfer.files[0]);
  });
}
// Stop an accidental drop outside the target from navigating away from the app.
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());
$('preview').addEventListener('error', () => {
  showError('The preview could not be decoded. Choose another PNG or JPEG.');
  $('analyze').disabled = true;
});
$('preview').addEventListener('load', () => {
  $('analyze').disabled = !ready || busy;
});

$('analyze').addEventListener('click', async () => {
  if (!selected || busy || !ready) return;
  busy = true;
  $('analyze').disabled = true;
  $('clear').disabled = true;
  $('choose').disabled = true;
  $('spinner').hidden = false;
  $('analyze-label').textContent = 'Analyzing image…';
  $('result-status').textContent = 'Processing';
  $('results-heading').parentElement.parentElement.setAttribute('aria-busy', 'true');
  showError('');
  try {
    // Raw bytes avoid multipart parsing and keep the image out of server storage.
    const response = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': selected.type }, body: selected });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed.');
    $('predicted-class').textContent = labels[data.predicted_class];
    $('top-score').textContent = `${(data.scores[data.predicted_class] * 100).toFixed(1)}%`;
    $('scores').replaceChildren();
    for (const [name, score] of Object.entries(data.scores).sort((a, b) => b[1] - a[1])) {
      const row = document.createElement('div');
      row.className = `score-row${name === data.predicted_class ? ' winner' : ''}`;
      const line = document.createElement('div');
      line.className = 'score-label';
      const label = document.createElement('span');
      label.textContent = labels[name];
      const value = document.createElement('span');
      value.className = 'score-value';
      value.textContent = `${(score * 100).toFixed(1)}%`;
      line.append(label, value);
      const track = document.createElement('div');
      track.className = 'score-track';
      const fill = document.createElement('div');
      fill.className = 'score-fill';
      fill.style.width = `${Math.max(0, Math.min(100, score * 100))}%`;
      track.append(fill);
      row.append(line, track);
      $('scores').append(row);
    }
    $('result-time').textContent = `Processed locally in ${(data.elapsed_ms / 1000).toFixed(2)} seconds`;
    $('empty-result').hidden = true;
    $('result').hidden = false;
    $('result-status').textContent = 'Complete';
  } catch (error) {
    resetResult();
    $('result-status').textContent = 'Prediction unavailable';
    showError(error.message || 'Could not connect to the local server.');
  } finally {
    busy = false;
    $('analyze').disabled = !ready || !selected;
    $('clear').disabled = false;
    $('choose').disabled = false;
    $('spinner').hidden = true;
    $('analyze-label').textContent = 'Run prediction';
    $('results-heading').parentElement.parentElement.removeAttribute('aria-busy');
  }
});

async function connect() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('Model unavailable');
    const status = await response.json();
    ready = status.ready;
    $('connection').textContent = ready ? 'Local model ready' : 'Model unavailable';
    $('connection').classList.toggle('ready', ready);
    $('device').textContent = status.device === 'cpu' ? 'CPU' : 'GPU';
    if (status.evaluation) {
      $('test-accuracy').textContent = `${(status.evaluation.accuracy * 100).toFixed(2)}%`;
      $('test-count').textContent = status.evaluation.images.toLocaleString();
    }
    $('analyze').disabled = !selected || !ready;
  } catch {
    ready = false;
    $('connection').textContent = 'Server unavailable';
    showError('Could not connect to the local model. Restart the server and refresh this page.');
  }
}
connect();
