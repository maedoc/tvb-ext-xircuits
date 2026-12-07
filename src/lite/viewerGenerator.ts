import { Contents } from '@jupyterlab/services';

const NOTEBOOKS_DIR = 'TVB_generated_notebooks';

export interface IOpenViewerRequest {
  component: string;
  component_id: string;
  component_inputs: Record<string, any>;
  path: string;
  xircuits_id: string;
  xircuits_filename: string;
}

export function stripLiteralQuotes(value: any): string {
  if (value === null || value === undefined) {
    return '';
  }
  const text = String(value).trim();
  if (
    text.length >= 2 &&
    text[0] === text[text.length - 1] &&
    (text[0] === "'" || text[0] === '"')
  ) {
    return text.slice(1, -1).trim();
  }
  return text;
}

export function normalizeXircuitsStem(xircuitsFilename: string): string {
  const cleaned = stripLiteralQuotes(xircuitsFilename);
  if (!cleaned) {
    return '';
  }
  const parts = cleaned.split('/');
  let base = parts[parts.length - 1] || '';
  if (base.endsWith('.xircuits')) {
    base = base.slice(0, -'.xircuits'.length);
  }
  if (!base) {
    return '';
  }
  return base.replace(/\W/g, '_');
}

export function resolveSbiViewerOutputDir(
  componentInputs: Record<string, any> | undefined,
  xircuitsFilename: string
): string {
  const inputs = componentInputs ?? {};
  const rawOut = stripLiteralQuotes(inputs['output_dir']);
  if (rawOut && rawOut !== 'None') {
    if (rawOut.startsWith('/')) {
      return rawOut;
    }
    return `/drive/${rawOut.replace(/^\.\//, '')}`;
  }
  const stem = normalizeXircuitsStem(xircuitsFilename);
  if (stem) {
    return `/drive/output/output_${stem}`;
  }
  return '';
}

function makeNotebook(
  cells: Array<{ cellType: 'markdown' | 'code'; source: string }>
): Record<string, any> {
  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: 'Python 3.13 (XPython)',
        language: 'python',
        name: 'xpython'
      },
      language_info: {
        name: 'python',
        version: '3.13.1'
      }
    },
    cells: cells.map(c =>
      c.cellType === 'markdown'
        ? {
            cell_type: 'markdown',
            metadata: {},
            source: c.source
          }
        : {
            cell_type: 'code',
            execution_count: null,
            metadata: {
              editable: true,
              deletable: false
            },
            outputs: [],
            source: c.source
          }
    )
  };
}

function pyRepr(s: string): string {
  return JSON.stringify(s);
}

function renderSimulationBankNotebook(outDir: string): Record<string, any> {
  const bankPath = outDir ? `${outDir}/simulation_bank.npz` : '';
  const code = [
    'import os',
    'import matplotlib.pyplot as plt',
    'import numpy as np',
    'from tvb.datatypes.inference import SimulationBank',
    '',
    `bank_path = ${pyRepr(bankPath)}`,
    'if not bank_path or not os.path.exists(bank_path):',
    "    print(f'SimulationBank file not found: {bank_path}')",
    'else:',
    '    bank = SimulationBank.from_file(bank_path)',
    "    print('n_sims:', bank.n_sims)",
    "    print('n_valid:', bank.n_valid)",
    "    print('param_names:', list(bank.param_names or []))",
    "    print('feature_names:', list(bank.feature_names or []))",
    '',
    '    theta = np.asarray(bank.theta, dtype=np.float64) if bank.theta is not None else np.empty((0, 0))',
    '    if theta.ndim == 1 and theta.size > 0:',
    '        theta = theta.reshape(-1, 1)',
    '    feats = np.asarray(bank.features, dtype=np.float64) if bank.features is not None else np.empty((0, 0))',
    '    if feats.ndim == 1 and feats.size > 0:',
    '        feats = feats.reshape(-1, 1)',
    '',
    '    n_rows = theta.shape[0] if theta.ndim >= 2 else 0',
    '    if bank.valid_mask is not None and np.asarray(bank.valid_mask).size == n_rows and n_rows > 0:',
    '        valid_mask = np.asarray(bank.valid_mask, dtype=bool).ravel()',
    '    else:',
    '        valid_mask = np.ones(n_rows, dtype=bool)',
    '    n_sims_total = int(bank.n_sims) if (bank.n_sims is not None and int(bank.n_sims) > 0) else n_rows',
    '    n_val = int(bank.n_valid) if bank.n_valid is not None else int(np.sum(valid_mask))',
    '    n_inv = max(0, n_sims_total - n_val)',
    '',
    '    theta_valid = theta[valid_mask] if (n_rows > 0 and valid_mask.size == n_rows and np.any(valid_mask)) else theta',
    '    p_names = list(bank.param_names or [])',
    '    if theta_valid.ndim == 2 and theta_valid.shape[0] > 0 and theta_valid.shape[1] > 0:',
    '        dim = theta_valid.shape[1]',
    '        fig, axes = plt.subplots(1, dim + 1, figsize=(3.6 * (dim + 1), 3.2), squeeze=False)',
    '        for d in range(dim):',
    '            ax = axes[0, d]',
    '            col = theta_valid[:, d]',
    '            col = col[np.isfinite(col)]',
    '            if col.size > 0:',
    "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C0', alpha=0.8, edgecolor='k', lw=0.4)",
    "            ax.set_title(p_names[d] if d < len(p_names) else f'theta_{d}')",
    "            ax.set_ylabel('Count')",
    '        ax_mask = axes[0, dim]',
    "        ax_mask.bar(['Valid', 'Invalid'], [n_val, n_inv], color=['C2', 'C3'], alpha=0.85)",
    "        ax_mask.set_title('Simulation Validity')",
    '        fig.tight_layout()',
    '    else:',
    "        print('No parameter samples available to plot.')",
    '',
    '    f_names = list(bank.feature_names or [])',
    '    feats_valid = (',
    '        feats[valid_mask]',
    '        if (feats.ndim >= 2 and feats.shape[0] == n_rows and valid_mask.size == n_rows and np.any(valid_mask))',
    '        else feats',
    '    )',
    '    if feats_valid.ndim == 2 and feats_valid.shape[0] > 0 and feats_valid.shape[1] > 0:',
    '        n_show = min(6, feats_valid.shape[1])',
    '        fig_f, axes_f = plt.subplots(1, n_show, figsize=(3.2 * n_show, 2.8), squeeze=False)',
    '        for j in range(n_show):',
    '            ax = axes_f[0, j]',
    '            col = feats_valid[:, j]',
    '            col = col[np.isfinite(col)]',
    '            if col.size > 0:',
    "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C1', alpha=0.8, edgecolor='k', lw=0.4)",
    "            ax.set_title(f_names[j] if j < len(f_names) else f'feature_{j}')",
    '        fig_f.tight_layout()',
    '    elif feats_valid.ndim == 3 and feats_valid.shape[0] > 0 and feats_valid.shape[1] > 0 and feats_valid.shape[2] > 0:',
    "        print('token_features_shape:', tuple(feats_valid.shape))",
    '        n_show = min(6, feats_valid.shape[2])',
    '        fig_f, axes_f = plt.subplots(1, n_show, figsize=(3.2 * n_show, 2.8), squeeze=False)',
    '        for j in range(n_show):',
    '            ax = axes_f[0, j]',
    '            col = feats_valid[:, :, j].ravel()',
    '            col = col[np.isfinite(col)]',
    '            if col.size > 0:',
    "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C1', alpha=0.8, edgecolor='k', lw=0.4)",
    "            ax.set_title(f'token_feat_{j}')",
    "            ax.set_ylabel('Count')",
    '        fig_f.tight_layout()',
    '    else:',
    "        print('No summary features available to plot.')",
    '    plt.show()'
  ].join('\n');

  return makeNotebook([
    { cellType: 'markdown', source: '# Prior-Predictive Simulation Bank' },
    {
      cellType: 'markdown',
      source:
        '#### Run the cell below to inspect bank diagnostics, prior parameter marginals, and summary feature distributions.'
    },
    { cellType: 'code', source: code }
  ]);
}

function renderCdeLossNotebook(outDir: string): Record<string, any> {
  const postPath = outDir ? `${outDir}/amortized_posterior.npz` : '';
  const code = [
    'import os',
    'import matplotlib.pyplot as plt',
    'import numpy as np',
    'from tvb.datatypes.inference import AmortizedPosterior',
    '',
    'def _normalize_histories(meta_list, fallback_arr):',
    '    if isinstance(meta_list, (list, tuple)) and len(meta_list) > 0:',
    '        return [np.asarray(h, dtype=np.float64).ravel() for h in meta_list]',
    '    if fallback_arr is None:',
    '        return []',
    '    arr = np.asarray(fallback_arr, dtype=np.float64)',
    '    if arr.size == 0:',
    '        return []',
    '    if arr.ndim == 2:',
    '        return [arr[i].ravel() for i in range(arr.shape[0])]',
    '    return [arr.ravel()]',
    '',
    `post_path = ${pyRepr(postPath)}`,
    'if not post_path or not os.path.exists(post_path):',
    "    print(f'AmortizedPosterior file not found: {post_path}')",
    'else:',
    '    post = AmortizedPosterior.from_file(post_path)',
    "    print('estimator_kind:', post.estimator_kind)",
    "    print('ensemble_size:', post.ensemble_size)",
    "    print('backend_kind:', post.backend_kind)",
    "    print('param_names:', list(post.param_names or []))",
    '',
    '    meta = dict(post.training_metadata or {})',
    "    train_curves = _normalize_histories(meta.get('loss_histories'), post.loss_history)",
    "    val_curves = _normalize_histories(meta.get('val_loss_histories'), post.val_loss_history)",
    '    n_members = max(len(train_curves), len(val_curves))',
    '',
    '    if n_members == 0:',
    "        print('No training or validation NLL history recorded.')",
    '    else:',
    '        fig, axes = plt.subplots(1, n_members, figsize=(4.5 * n_members, 3.5), squeeze=False)',
    '        for idx in range(n_members):',
    '            ax = axes[0, idx]',
    '            tr = train_curves[idx] if idx < len(train_curves) else np.empty(0)',
    '            va = val_curves[idx] if idx < len(val_curves) else np.empty(0)',
    '            if tr.size > 0:',
    "                ax.plot(np.arange(1, tr.size + 1), tr, label='Train NLL', lw=1.6)",
    '            if va.size > 0:',
    '                if tr.size > 0 and va.size != tr.size:',
    '                    vx = np.linspace(1.0, float(tr.size), va.size)',
    '                else:',
    '                    vx = np.arange(1, va.size + 1)',
    "                ax.plot(vx, va, label='Val NLL', ls='--', lw=1.6)",
    "            ax.set_xlabel('Epoch')",
    "            ax.set_ylabel('NLL')",
    "            ax.set_title(f'Member {idx} ({post.estimator_kind})')",
    '            if tr.size > 0 or va.size > 0:',
    "                ax.legend(loc='best')",
    '        fig.tight_layout()',
    '        plt.show()'
  ].join('\n');

  return makeNotebook([
    { cellType: 'markdown', source: '# CDE Training Loss Curves' },
    {
      cellType: 'markdown',
      source:
        '#### Run the cell below to inspect `AmortizedPosterior` metadata and training vs. validation NLL curves across ensemble members.'
    },
    { cellType: 'code', source: code }
  ]);
}

function renderCalibrationReportNotebook(outDir: string): Record<string, any> {
  const reportPath = outDir ? `${outDir}/calibration_report.npz` : '';
  const code = [
    'import os',
    'import matplotlib.pyplot as plt',
    'import numpy as np',
    'from tvb.datatypes.inference import PosteriorCalibrationReport',
    'from tvb.inference import calibration_plot, sbc_histogram',
    '',
    `report_path = ${pyRepr(reportPath)}`,
    'if not report_path or not os.path.exists(report_path):',
    "    print(f'PosteriorCalibrationReport file not found: {report_path}')",
    'else:',
    '    report = PosteriorCalibrationReport.from_file(report_path)',
    "    print('param_names:', list(report.param_names or []))",
    "    print('n_calibration:', report.n_calibration, 'n_posterior_samples:', report.n_posterior_samples)",
    "    if report.ks_pvalues is not None and np.asarray(report.ks_pvalues).size > 0:",
    "        print('ks_pvalues:', np.asarray(report.ks_pvalues))",
    '    if report.coverage_levels is not None and np.asarray(report.coverage_levels).size > 0:',
    "        print('coverage_levels:', np.asarray(report.coverage_levels))",
    '        if report.central_coverage is not None:',
    "            print('central_coverage:', np.asarray(report.central_coverage))",
    '        if report.hpd_coverage is not None:',
    "            print('hpd_coverage:', np.asarray(report.hpd_coverage))",
    '    if report.shrinkage is not None and np.asarray(report.shrinkage).size > 0:',
    "        print('mean_shrinkage:', np.nanmean(np.asarray(report.shrinkage), axis=0))",
    '    if report.zscore is not None and np.asarray(report.zscore).size > 0:',
    "        print('mean_abs_zscore:', np.nanmean(np.abs(np.asarray(report.zscore)), axis=0))",
    '',
    "    ranks = np.asarray(report.sbc_ranks) if getattr(report, 'sbc_ranks', None) is not None else np.empty((0,))",
    '    if ranks.size > 0:',
    '        calibration_plot(report)',
    '        if int(report.n_posterior_samples or 0) > 0:',
    '            nb = min(20, max(5, int((report.n_calibration or 10) // 10) or 10))',
    '            sbc_histogram(',
    '                ranks,',
    '                n_posterior_samples=int(report.n_posterior_samples),',
    '                n_bins=nb,',
    '                plot=True,',
    '                param_names=list(report.param_names or []) or None,',
    '            )',
    '    else:',
    "        print('No SBC ranks available for calibration plots.')",
    '    plt.show()'
  ].join('\n');

  return makeNotebook([
    {
      cellType: 'markdown',
      source: '# Posterior Calibration Report (SBC & Coverage)'
    },
    {
      cellType: 'markdown',
      source:
        '#### Run the cell below to plot empirical vs. nominal coverage, shrinkage vs. |z-score|, and Simulation-Based Calibration (SBC) rank histograms.'
    },
    { cellType: 'code', source: code }
  ]);
}

function renderPosteriorResultNotebook(outDir: string): Record<string, any> {
  const resultPath = outDir ? `${outDir}/posterior_result.npz` : '';
  const trueThetaPath = outDir ? `${outDir}/true_theta.npy` : '';
  const code = [
    'import os',
    'import matplotlib.pyplot as plt',
    'import numpy as np',
    'from tvb.datatypes.inference import PosteriorResult',
    'from tvb.inference import pairplot',
    '',
    `result_path = ${pyRepr(resultPath)}`,
    `true_theta_path = ${pyRepr(trueThetaPath)}`,
    'if not result_path or not os.path.exists(result_path):',
    "    print(f'PosteriorResult file not found: {result_path}')",
    'else:',
    '    result = PosteriorResult.from_file(result_path)',
    '    true_theta = np.load(true_theta_path, allow_pickle=False) if (true_theta_path and os.path.exists(true_theta_path)) else None',
    '    p_names = list(result.param_names or [])',
    "    print('param_names:', p_names)",
    "    print('posterior_mean:', result.posterior_mean)",
    "    print('posterior_std:', result.posterior_std)",
    "    print('map_estimate:', result.map_estimate)",
    '',
    '    samples = np.asarray(result.samples, dtype=np.float64) if result.samples is not None else np.empty((0, 0))',
    '    if samples.ndim == 1 and samples.size > 0:',
    '        samples = samples.reshape(-1, 1)',
    '    if samples.ndim == 2 and samples.shape[0] > 0:',
    '        samples = samples[np.all(np.isfinite(samples), axis=1)]',
    '    if samples.ndim == 2 and samples.shape[0] > 0 and samples.shape[1] > 0:',
    '        pairplot(samples, true_theta=true_theta, param_names=p_names or None)',
    '    else:',
    "        print('No finite posterior samples available for pairplot.')",
    '',
    '    eigvals = (',
    '        np.asarray(result.active_eigenvalues, dtype=np.float64).ravel()',
    '        if result.active_eigenvalues is not None',
    '        else np.empty(0, dtype=np.float64)',
    '    )',
    '    if eigvals.size > 0 and np.all(np.isfinite(eigvals)):',
    '        eigvecs = (',
    '            np.asarray(result.active_eigenvectors, dtype=np.float64)',
    '            if result.active_eigenvectors is not None',
    '            else np.empty((0, 0), dtype=np.float64)',
    '        )',
    '        n_panels = 2 if eigvecs.ndim == 2 and eigvecs.size > 0 else 1',
    '        fig_as, axes_as = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 3.6), squeeze=False)',
    '        ax_scree = axes_as[0, 0]',
    '        xpos = np.arange(eigvals.size)',
    "        ax_scree.bar(xpos, eigvals, color='C0', alpha=0.85, edgecolor='k', lw=0.4)",
    '        ax_scree.set_xticks(xpos)',
    "        ax_scree.set_xticklabels([f'AS{k}' for k in xpos])",
    "        ax_scree.set_ylabel('Eigenvalue')",
    "        ax_scree.set_title('Active Subspace Scree')",
    '        if n_panels == 2:',
    '            ax_vec = axes_as[0, 1]',
    "            im = ax_vec.imshow(eigvecs, aspect='auto', cmap='RdBu_r')",
    '            fig_as.colorbar(im, ax=ax_vec)',
    "            ax_vec.set_xlabel('Active mode')",
    '            if p_names and len(p_names) == eigvecs.shape[0]:',
    '                ax_vec.set_yticks(np.arange(len(p_names)))',
    '                ax_vec.set_yticklabels(p_names)',
    "            ax_vec.set_title('Active Eigenvectors')",
    '        fig_as.tight_layout()',
    '    plt.show()'
  ].join('\n');

  return makeNotebook([
    { cellType: 'markdown', source: '# Posterior Pairplot & Active Subspace' },
    {
      cellType: 'markdown',
      source:
        '#### Run the cell below to visualize 1D/2D posterior marginals (with optional `true_theta`) and active subspace eigenspectrum diagnostics.'
    },
    { cellType: 'code', source: code }
  ]);
}

function renderUnsupportedViewerNotebook(componentName: string): Record<string, any> {
  return makeNotebook([
    {
      cellType: 'markdown',
      source: `# Viewer for ${componentName}\n\nInteractive \`tvbwidgets\` viewers are not bundled in this browser-only JupyterLite distribution; the 4 SBI/CDE viewers (\`OnlineSimulationBank\`, \`TrainPosteriorCDE\`, \`CalibratePosterior\`, \`InferPosterior\`) are supported.`
    },
    {
      cellType: 'code',
      source: `print(${pyRepr(`Viewer for ${componentName} requires tvb-widgets (server JupyterLab mode).`)})`
    }
  ]);
}

async function ensureDirectory(
  contents: Contents.IManager,
  dirPath: string
): Promise<void> {
  const parts = dirPath.split('/').filter(Boolean);
  let cur = '';
  for (const part of parts) {
    cur = cur ? `${cur}/${part}` : part;
    try {
      await contents.get(cur, { content: false });
    } catch {
      await contents.save(cur, { type: 'directory' });
    }
  }
}

export async function generateAndSaveViewerNotebook(
  contents: Contents.IManager,
  req: IOpenViewerRequest
): Promise<string> {
  const outDir = resolveSbiViewerOutputDir(
    req.component_inputs,
    req.xircuits_filename
  );

  let nbJson: Record<string, any>;
  switch (req.component) {
    case 'OnlineSimulationBank':
      nbJson = renderSimulationBankNotebook(outDir);
      break;
    case 'TrainPosteriorCDE':
      nbJson = renderCdeLossNotebook(outDir);
      break;
    case 'CalibratePosterior':
      nbJson = renderCalibrationReportNotebook(outDir);
      break;
    case 'InferPosterior':
      nbJson = renderPosteriorResultNotebook(outDir);
      break;
    default:
      nbJson = renderUnsupportedViewerNotebook(req.component);
      break;
  }

  const xircuitsId = (req.xircuits_id || 'default').replace(/[^A-Za-z0-9_-]/g, '_');
  const notebookDir = `${NOTEBOOKS_DIR}/${xircuitsId}`;
  await ensureDirectory(contents, notebookDir);

  const notebookPath = `${notebookDir}/${req.component}_widget.ipynb`;
  await contents.save(notebookPath, {
    type: 'file',
    format: 'json',
    content: nbJson
  });

  return notebookPath;
}
