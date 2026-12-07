import { PageConfig } from '@jupyterlab/coreutils';

/**
 * Returns true when running inside a browser-only JupyterLite environment
 * without a Tornado /xircuits/* server backend.
 */
export function isLiteMode(): boolean {
  const flag = PageConfig.getOption('xircuitsLiteMode');
  if (flag === 'true' || flag === '1') {
    return true;
  }
  if (PageConfig.getOption('contentsAllJsonFile')) {
    return true;
  }
  const liteSettings = PageConfig.getOption('litePluginSettings');
  if (liteSettings && liteSettings.trim().length > 0) {
    return true;
  }
  if (
    typeof document !== 'undefined' &&
    document
      .getElementById('jupyter-config-data')
      ?.hasAttribute('data-jupyter-lite-root')
  ) {
    return true;
  }
  return false;
}

/**
 * Resolve a valid JupyterLite kernel name (e.g. 'xpython'), avoiding
 * JupyterLite's static defaultKernelName ('python') when it has no factory.
 */
export function resolveLiteKernelName(specs: any): string {
  const map = specs?.kernelspecs;
  if (map && typeof map === 'object') {
    if (specs.default && map[specs.default]) {
      return specs.default;
    }
    if (map['xpython']) {
      return 'xpython';
    }
    const keys = Object.keys(map);
    if (keys.length > 0) {
      return keys[0];
    }
  }
  return 'xpython';
}
