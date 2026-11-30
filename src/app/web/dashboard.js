const notice = document.querySelector('#notice');
const healthDetails = document.querySelector('#health');
const refreshButton = document.querySelector('#refresh');

async function request(path, options) {
  const response = await fetch(path, { ...options, signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function table(id, rows, columns, empty) {
  const body = document.getElementById(id);
  body.replaceChildren();
  if (!rows.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = columns;
    cell.textContent = empty;
    return;
  }
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
}

async function refresh() {
  refreshButton.disabled = true;
  notice.textContent = 'Loading serving and registry data…';
  try {
    const [health, metrics, versions, activations] = await Promise.all(
      ['/health', '/metrics', '/model/versions', '/model/activations'].map(path => request(path)),
    );
    healthDetails.replaceChildren();
    const latency = metrics.requests ? `${(metrics.latency_seconds_sum * 1000 / metrics.requests).toFixed(1)} ms` : '—';
    for (const [label, value] of Object.entries({
      'Service': health.model_loaded ? 'Serving' : 'Model unavailable',
      'Registered active': health.registered_active_version ?? '—',
      'Worker serving': health.serving_version ?? '—',
      'Prediction requests': metrics.requests, 'Failed predictions': metrics.failed, 'Mean latency': latency,
    })) {
      const group = document.createElement('div');
      for (const [tag, text] of [['dt', label], ['dd', value]]) {
        const element = document.createElement(tag);
        element.textContent = text;
        group.append(element);
      }
      healthDetails.append(group);
    }
    table('versions', versions.map(version => {
      const accuracy = version.manifest.accuracy;
      return [version.version, version.status, typeof accuracy === 'number' ? `${(accuracy * 100).toFixed(1)}%` : '—'];
    }), 3, 'No model versions are registered.');
    table('activations', activations.map(event => [
      event.sequence, event.version, event.operation ?? 'Unclassified historical activation', event.activated_at,
    ]), 4, 'No activations are recorded.');
    if (health.registry_status === 'available') {
      const reports = await request('/monitoring/drift');
      table('drift', reports.map(report => [
        new Date(report.window_end).toLocaleString(), report.model_version, report.observation_count,
        report.feature_status.replace(/_/g, ' '), report.prediction_status.replace(/_/g, ' '),
        report.performance_status.replace(/_/g, ' '),
      ]), 6, 'No drift reports are stored.');
    } else {
      table('drift', [], 6, 'The model registry is unavailable.');
    }
    notice.textContent = health.restart_required ? 'Restart this serving worker to apply the registered version.' : '';
  } catch (error) {
    notice.textContent = `Could not refresh model operations (${error.message}).`;
  } finally {
    refreshButton.disabled = false;
  }
}

document.querySelector('#predict').addEventListener('submit', async event => {
  event.preventDefault();
  const output = document.querySelector('#prediction');
  event.submitter.disabled = true;
  output.textContent = 'Running prediction…';
  try {
    const inputs = JSON.parse(document.querySelector('#inputs').value);
    const result = await request('/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ inputs }),
    });
    output.textContent = JSON.stringify({ predictions: result.predictions, model_version: result.metadata.model_version }, null, 2);
    await refresh();
  } catch (error) {
    output.textContent = `Prediction failed (${error.message}).`;
  } finally {
    event.submitter.disabled = false;
  }
});
refreshButton.addEventListener('click', refresh);
refresh();
