import { JupyterFrontEnd } from '@jupyterlab/application';
import { Contents } from '@jupyterlab/services';
import { recursiveCompileViaContents } from './compiler';
import { LITE_COMPONENTS_RESPONSE } from './generated/componentsData';
import { LITE_LIBRARY_CONFIG_RESPONSE } from './generated/libraryConfigData';
import {
  generateAndSaveViewerNotebook,
  IOpenViewerRequest
} from './viewerGenerator';

let liteContentsManager: Contents.IManager | null = null;

export function initLiteTransport(app: JupyterFrontEnd): void {
  liteContentsManager = app.serviceManager.contents;
}

function getContentsManager(): Contents.IManager {
  if (!liteContentsManager) {
    throw new Error('JupyterLite ContentsManager not initialized.');
  }
  return liteContentsManager;
}

function parseJsonBody(init: RequestInit): any {
  if (typeof init.body === 'string' && init.body.length > 0) {
    return JSON.parse(init.body);
  }
  return {};
}

export async function handleLiteRequest<T>(
  endPoint = '',
  init: RequestInit = {}
): Promise<T> {
  const method = (init.method || 'GET').toUpperCase();
  const route = endPoint.replace(/^\/+/, '');

  if (route === 'components/' && method === 'GET') {
    return LITE_COMPONENTS_RESPONSE as T;
  }

  if (route === 'components/' && method === 'POST') {
    const body = parseJsonBody(init) as IOpenViewerRequest;
    const widgetPath = await generateAndSaveViewerNotebook(
      getContentsManager(),
      body
    );
    return { widget: widgetPath } as unknown as T;
  }

  if (route === 'file/compile-recursive' && method === 'POST') {
    const body = parseJsonBody(init);
    try {
      await recursiveCompileViaContents(
        getContentsManager(),
        body.filePath,
        body.outPath,
        body.pythonPaths ?? {}
      );
      return { message: 'completed' } as unknown as T;
    } catch (err) {
      return {
        message: `Compilation failed: ${err instanceof Error ? err.message : String(err)}`
      } as unknown as T;
    }
  }

  if (route === 'components_edit/') {
    return { models_exist: false } as unknown as T;
  }

  if (route === 'config/split_mode') {
    return { splitMode: 'split-bottom' } as unknown as T;
  }

  if (route === 'config/run') {
    return {
      run_types: [],
      run_types_config: [],
      err_msg: ''
    } as unknown as T;
  }

  if (route === 'library/get_config') {
    return LITE_LIBRARY_CONFIG_RESPONSE as T;
  }

  if (route === 'library/reload_config') {
    return {
      status: 'OK',
      message: 'Static Lite library config active.'
    } as unknown as T;
  }

  if (route === 'home_directory/') {
    const body = parseJsonBody(init);
    return {
      homeDirectory: body.node_path || ''
    } as unknown as T;
  }

  if (route === 'library/install' || route === 'library/new') {
    return {
      status: 'ERROR',
      error: 'Not supported in browser-only JupyterLite mode.'
    } as unknown as T;
  }

  console.warn(`Unhandled JupyterLite xircuits route: ${method} ${route}`);
  return {} as T;
}
