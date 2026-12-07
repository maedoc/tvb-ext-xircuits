import { Contents } from '@jupyterlab/services';
import { CodeGenerator } from './generator';
import { XircuitsFileParser } from './parser';
import { IRawXircuitsFile } from './types';

export { CodeGenerator, XircuitsFileParser };

function dirname(filePath: string): string {
  const idx = filePath.lastIndexOf('/');
  return idx === -1 ? '' : filePath.slice(0, idx);
}

function basename(filePath: string): string {
  const idx = filePath.lastIndexOf('/');
  return idx === -1 ? filePath : filePath.slice(idx + 1);
}

function normalizePosixPath(path: string): string {
  const parts = path.split('/');
  const stack: string[] = [];
  for (const part of parts) {
    if (!part || part === '.') {
      continue;
    }
    if (part === '..') {
      if (stack.length > 0) {
        stack.pop();
      }
    } else {
      stack.push(part);
    }
  }
  return stack.join('/');
}

function joinPosixPath(base: string, rel: string): string {
  if (!base) {
    return normalizePosixPath(rel);
  }
  return normalizePosixPath(`${base}/${rel}`);
}

export function compileXircuitsContent(
  jsonContent: string | IRawXircuitsFile,
  outputFilePath: string,
  componentPythonPaths: Record<string, string> = {}
): string {
  const parser = new XircuitsFileParser();
  const graph = parser.parse(jsonContent);
  const generator = new CodeGenerator(graph, componentPythonPaths);
  return generator.generate(outputFilePath);
}

async function readTextIfExists(
  contents: Contents.IManager,
  path: string
): Promise<string | null> {
  try {
    const model = await contents.get(path, { content: true, format: 'text' });
    return typeof model.content === 'string'
      ? model.content
      : JSON.stringify(model.content);
  } catch {
    return null;
  }
}

export async function recursiveCompileViaContents(
  contents: Contents.IManager,
  inputFilePath: string,
  outputFilePath?: string,
  componentPythonPaths: Record<string, string> = {},
  visitedFiles: Set<string> = new Set(),
  baseDir?: string
): Promise<void> {
  const normInput = normalizePosixPath(inputFilePath);
  const effBaseDir = baseDir !== undefined ? baseDir : dirname(normInput);

  if (visitedFiles.has(normInput)) {
    return;
  }
  visitedFiles.add(normInput);

  const rawText = await readTextIfExists(contents, normInput);
  if (rawText === null) {
    throw new Error(`Could not read workflow file: ${normInput}`);
  }

  let data: IRawXircuitsFile;
  try {
    data = JSON.parse(rawText);
  } catch (err) {
    throw new Error(`Invalid JSON in ${normInput}: ${String(err)}`);
  }

  for (const layer of data.layers ?? []) {
    if (layer.models && typeof layer.models === 'object') {
      for (const model of Object.values(layer.models)) {
        const extras = model?.extras ?? {};
        if (extras.type === 'xircuits_workflow' && typeof extras.path === 'string') {
          const pyPath: string = extras.path;
          const candidates = [
            joinPosixPath(dirname(normInput), pyPath).replace(/\.py$/, '.xircuits'),
            joinPosixPath(effBaseDir, pyPath).replace(/\.py$/, '.xircuits'),
            joinPosixPath(dirname(normInput), basename(pyPath)).replace(/\.py$/, '.xircuits')
          ];
          for (const candidate of candidates) {
            const exists = await readTextIfExists(contents, candidate);
            if (exists !== null) {
              await recursiveCompileViaContents(
                contents,
                candidate,
                undefined,
                componentPythonPaths,
                visitedFiles,
                effBaseDir
              );
              break;
            }
          }
        }
      }
    }
  }

  const pyOutputPath =
    outputFilePath && outputFilePath.trim()
      ? normalizePosixPath(outputFilePath)
      : normInput.replace(/\.xircuits$/, '.py');

  const pyCode = compileXircuitsContent(data, pyOutputPath, componentPythonPaths);
  await contents.save(pyOutputPath, {
    type: 'file',
    format: 'text',
    content: pyCode
  });
}
