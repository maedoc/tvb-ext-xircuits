import { DYNAMIC_PORTS, ICompilerNode, ICompilerPort } from './types';

function pyStringLiteral(value: string): string {
  return JSON.stringify(value);
}

function toPythonLiteralValue(val: any): string {
  if (val === null || val === undefined) {
    return 'None';
  }
  if (typeof val === 'boolean') {
    return val ? 'True' : 'False';
  }
  if (typeof val === 'number') {
    if (!Number.isFinite(val)) {
      return 'None';
    }
    return String(val);
  }
  if (typeof val === 'string') {
    return pyStringLiteral(val);
  }
  if (Array.isArray(val)) {
    return '[' + val.map(v => toPythonLiteralValue(v)).join(', ') + ']';
  }
  if (typeof val === 'object') {
    const entries = Object.entries(val).map(
      ([k, v]) => `${pyStringLiteral(k)}: ${toPythonLiteralValue(v)}`
    );
    return '{' + entries.join(', ') + '}';
  }
  return String(val);
}

function getValueExprFromLiteralPort(port: ICompilerPort): {
  expr: string;
  pyType: string;
} {
  const srcType = port.source.type;
  const label = port.sourceLabel ?? '';

  if (srcType === 'string' || srcType === 'secret' || srcType === 'numpy.ndarray') {
    return { expr: pyStringLiteral(label), pyType: 'str' };
  }
  if (srcType === 'list') {
    const parsed = JSON.parse('[' + label + ']');
    return { expr: toPythonLiteralValue(parsed), pyType: 'list' };
  }
  if (srcType === 'dict') {
    const parsed = JSON.parse('{' + label + '}');
    return { expr: toPythonLiteralValue(parsed), pyType: 'dict' };
  }
  if (srcType === 'chat') {
    const parsed = JSON.parse(label);
    return { expr: toPythonLiteralValue(parsed), pyType: 'list' };
  }
  if (srcType === 'tuple') {
    const trimmed = label.trim();
    if (trimmed === '') {
      return { expr: '()', pyType: 'tuple' };
    }
    if (trimmed.startsWith('(') && trimmed.endsWith(')')) {
      return { expr: trimmed, pyType: 'tuple' };
    }
    // Single entry tuple vs multi-entry tuple
    const inner = trimmed.endsWith(',') ? trimmed : trimmed.includes(',') ? trimmed : `${trimmed},`;
    return { expr: `(${inner})`, pyType: 'tuple' };
  }
  if (srcType === 'boolean') {
    const trimmed = label.trim();
    if (trimmed === 'true') {
      return { expr: 'True', pyType: 'bool' };
    }
    if (trimmed === 'false') {
      return { expr: 'False', pyType: 'bool' };
    }
    return { expr: trimmed, pyType: 'bool' };
  }
  if (srcType === 'int') {
    return { expr: label.trim(), pyType: 'int' };
  }
  if (srcType === 'float') {
    return { expr: label.trim(), pyType: 'float' };
  }
  return { expr: label.trim(), pyType: 'object' };
}

function basename(filePath: string): string {
  const parts = filePath.split('/');
  return parts[parts.length - 1] || filePath;
}

export class CodeGenerator {
  private graph: ICompilerNode[];
  private componentPythonPaths: Record<string, string>;

  constructor(
    graph: ICompilerNode[],
    componentPythonPaths: Record<string, string> = {}
  ) {
    this.graph = graph;
    this.componentPythonPaths = componentPythonPaths;
  }

  generate(outputFilePath: string): string {
    const outputFilename = basename(outputFilePath);
    const flowName = outputFilename.replace(/\.py$/, '').replace(/\W/g, '_');

    const sections: string[] = [];
    const sysPathLines = this.generatePythonPath();
    if (sysPathLines.length > 0) {
      sections.push(sysPathLines.join('\n'));
    }
    sections.push(this.generateFixedImports());

    const compImports = this.generateComponentImports();
    if (compImports.length > 0) {
      sections.push(compImports.join('\n'));
    }

    sections.push(this.generateFlows(flowName));
    sections.push(this.generateMain(flowName));
    sections.push(this.generateTrailer(flowName));

    return sections.join('\n\n') + '\n';
  }

  private buildNodeSet(): ICompilerNode[] {
    const visited = new Set<ICompilerNode>();
    const queue: ICompilerNode[] = [...this.graph];
    while (queue.length > 0) {
      const current = queue.pop()!;
      visited.add(current);
      for (const port of current.ports) {
        if (!visited.has(port.target)) {
          queue.push(port.target);
        }
        if (!visited.has(port.source)) {
          queue.push(port.source);
        }
      }
    }
    return Array.from(visited);
  }

  private generatePythonPath(): string[] {
    const nodes = this.buildNodeSet();
    const neededPaths = new Set<string>();
    for (const node of nodes) {
      const p = this.componentPythonPaths[node.name];
      if (p) {
        neededPaths.add(p);
      }
    }
    if (neededPaths.size === 0) {
      return [];
    }
    const lines = ['import sys'];
    for (const p of neededPaths) {
      lines.push(`sys.path.append(${pyStringLiteral(p)})`);
    }
    return lines;
  }

  private generateFixedImports(): string {
    return [
      'from argparse import ArgumentParser',
      'from xai_components.base import SubGraphExecutor, InArg, OutArg, Component, xai_component, parse_bool'
    ].join('\n');
  }

  private generateComponentImports(): string[] {
    const nodes = this.buildNodeSet();
    const seen = new Set<string>();
    const uniqueComponents: Array<{ name: string; file: string }> = [];

    for (const n of nodes) {
      if (n.file) {
        const key = `${n.name}::${n.file}`;
        if (!seen.has(key)) {
          seen.add(key);
          uniqueComponents.push({ name: n.name, file: n.file });
        }
      }
    }

    uniqueComponents.sort((a, b) => (a.file < b.file ? -1 : a.file > b.file ? 1 : 0));

    const grouped = new Map<string, string[]>();
    for (const c of uniqueComponents) {
      const list = grouped.get(c.file) ?? [];
      list.push(c.name);
      grouped.set(c.file, list);
    }

    const imports: string[] = [];
    for (const [file, compNames] of grouped.entries()) {
      const mod = file.slice(0, -3).split('/').join('.');
      imports.push(`from ${mod} import ${compNames.join(', ')}`);
    }
    return imports;
  }

  private generateFlows(flowName: string): string {
    const nodes = this.buildNodeSet();
    const componentNodes = nodes.filter(n => Boolean(n.file));
    const namedNodes = new Map<string, string>();
    componentNodes.forEach((n, idx) => {
      namedNodes.set(n.id, `self.c_${idx}`);
    });

    const finishNode = nodes.find(n => n.name === 'Finish' && n.type === 'Finish');
    if (!finishNode) {
      throw new Error('Workflow must contain a Finish node.');
    }

    const initLines: string[] = [];
    const argsLines: string[] = [];
    const existingArgs = new Set<string>();

    for (const n of componentNodes) {
      const varRef = namedNodes.get(n.id)!;
      initLines.push(`${varRef} = ${n.name}()`);
      initLines.push(`${varRef}.__id__ = ${pyStringLiteral(n.id)}`);
    }

    const typeMapping: Record<string, string> = {
      int: 'int',
      string: 'str',
      boolean: 'bool',
      float: 'float',
      secret: 'str',
      any: 'any'
    };

    const argPattern = /^Argument \((.+?)\): (.+)$/;

    for (const node of componentNodes) {
      // Argument connections
      for (const port of node.ports) {
        if (
          port.direction === 'in' &&
          port.type === 'triangle-link' &&
          port.source.name.startsWith('Argument ')
        ) {
          const match = argPattern.exec(port.source.name);
          if (!match) {
            continue;
          }
          const argType = typeMapping[match[1]] ?? 'any';
          const argName = match[2];
          const targetExpr = `${namedNodes.get(port.target.id)}.${port.targetLabel}`;
          initLines.push(`${targetExpr}.connect(self.${argName})`);
          if (!existingArgs.has(argName)) {
            argsLines.push(`${argName}: InArg[${argType}]`);
            existingArgs.add(argName);
          }
        }
      }

      // Regular in connections
      for (const port of node.ports) {
        if (
          port.direction === 'in' &&
          port.type !== 'triangle-link' &&
          !(DYNAMIC_PORTS as readonly string[]).includes(port.dataType)
        ) {
          const targetExpr = `${namedNodes.get(port.target.id)}.${port.targetLabel}`;
          if (!namedNodes.has(port.source.id)) {
            const { expr } = getValueExprFromLiteralPort(port);
            initLines.push(`${targetExpr}.value = ${expr}`);
          } else {
            const sourceExpr = `${namedNodes.get(port.source.id)}.${port.sourceLabel}`;
            initLines.push(`${targetExpr}.connect(${sourceExpr})`);
          }
        }
      }

      // Dynamic port connections
      const dynaports = node.ports.filter(
        p =>
          p.direction === 'in' &&
          p.type !== 'triangle-link' &&
          (DYNAMIC_PORTS as readonly string[]).includes(p.dataType)
      );
      const portsByVarName = new Map<string, ICompilerPort[]>();
      for (const port of dynaports) {
        const list = portsByVarName.get(port.varName) ?? [];
        list.push(port);
        portsByVarName.set(port.varName, list);
      }
      for (const [, ports] of portsByVarName.entries()) {
        const elements: string[] = [];
        for (const port of ports) {
          if (!namedNodes.has(port.source.id)) {
            elements.push(getValueExprFromLiteralPort(port).expr);
          } else {
            elements.push(`${namedNodes.get(port.source.id)}.${port.sourceLabel}`);
          }
        }
        let assignmentValue: string;
        if (ports[0].dataType === 'dynatuple') {
          assignmentValue =
            elements.length === 1
              ? `(${elements[0]},)`
              : `(${elements.join(', ')})`;
        } else {
          assignmentValue = `[${elements.join(', ')}]`;
        }
        const targetExpr = `${namedNodes.get(ports[0].target.id)}.${ports[0].varName}`;
        initLines.push(`${targetExpr}.value = ${assignmentValue}`);
      }
    }

    // Finish output connections
    const finishPorts = finishNode.ports.filter(p => p.dataType === 'dynalist');
    finishPorts.forEach((port, idx) => {
      const portName = idx > 0 ? `output_${idx}` : 'output';
      const targetExpr = `self.${portName}`;
      let portType: string;
      if (!namedNodes.has(port.source.id)) {
        const lit = getValueExprFromLiteralPort(port);
        portType = lit.pyType;
        initLines.push(`${targetExpr}.value = ${lit.expr}`);
      } else {
        portType = typeMapping[port.sourceType] ?? port.sourceType;
        const sourceExpr = `${namedNodes.get(port.source.id)}.${port.sourceLabel}`;
        initLines.push(`${targetExpr}.connect(${sourceExpr})`);
      }
      argsLines.push(`${portName}: OutArg[${portType}]`);
    });

    // Control flow
    for (const node of componentNodes) {
      let hasNext = false;
      for (const port of node.ports) {
        if (port.direction === 'out' && port.type === 'triangle-link') {
          if (port.name === 'out-0') {
            hasNext = true;
            const targetVar = namedNodes.get(port.target.id) ?? 'None';
            initLines.push(`${namedNodes.get(port.source.id)}.next = ${targetVar}`);
          } else if (port.name.startsWith('out-flow-')) {
            const branchName = port.name.slice('out-flow-'.length);
            const targetVar = namedNodes.get(port.target.id);
            const rhs = targetVar ? `SubGraphExecutor(${targetVar})` : 'None';
            initLines.push(`${namedNodes.get(port.source.id)}.${branchName} = ${rhs}`);
          }
        }
      }
      if (!hasNext) {
        initLines.push(`${namedNodes.get(node.id)}.next = None`);
      }
    }

    // Start node list
    for (const node of this.graph) {
      const varRef = namedNodes.get(node.id);
      if (varRef) {
        initLines.push(`self.__start_nodes__.append(${varRef})`);
      }
    }

    argsLines.sort((a, b) => {
      const idA = a.split(':')[0];
      const idB = b.split(':')[0];
      return idA < idB ? -1 : idA > idB ? 1 : 0;
    });

    const firstTargetId = this.graph[0]?.ports[0]?.target?.id;
    const firstTargetRef = firstTargetId ? namedNodes.get(firstTargetId) : undefined;
    if (!firstTargetRef) {
      throw new Error('Start node is not connected to any component node.');
    }

    const classLines: string[] = [
      '@xai_component(type="xircuits_workflow")',
      `class ${flowName}(Component):`
    ];
    for (const argLine of argsLines) {
      classLines.push(`    ${argLine}`);
    }
    classLines.push(
      '    def __init__(self, id: str = None):',
      '        super().__init__()',
      '        self.__id__ = id',
      '        self.__start_nodes__ = []'
    );
    for (const line of initLines) {
      classLines.push(`        ${line}`);
    }
    classLines.push(
      '',
      '    def execute(self, ctx):',
      '        for node in self.__start_nodes__:',
      "            if hasattr(node, 'init'):",
      '                node.init(ctx)',
      `        SubGraphExecutor(${firstTargetRef}).do(ctx)`
    );

    return classLines.join('\n');
  }

  private generateMain(flowName: string): string {
    const nodes = this.buildNodeSet();
    const finishNode = nodes.find(n => n.name === 'Finish' && n.type === 'Finish')!;
    const argNodes = nodes.filter(n => n.name.startsWith('Argument ') && !n.file);
    const argPattern = /^Argument \(.+?\): (.+)$/;

    const lines: string[] = [
      'def main(args):',
      '    import pprint',
      '    ctx = {}',
      "    ctx['args'] = args",
      `    flow = ${flowName}()`,
      '    flow.next = None'
    ];

    for (const arg of argNodes) {
      const m = argPattern.exec(arg.name);
      if (m) {
        const argName = m[1];
        lines.push(`    flow.${argName}.value = args.${argName}`);
      }
    }

    lines.push('    flow.do(ctx)');

    const finishPorts = finishNode.ports.filter(p => p.dataType === 'dynalist');
    finishPorts.forEach((_, idx) => {
      const portName = idx > 0 ? `output_${idx}` : 'output';
      lines.push(`    print('${portName}:')`);
      lines.push(`    pprint.pprint(flow.${portName}.value)`);
    });

    return lines.join('\n');
  }

  private generateTrailer(flowName: string): string {
    const nodes = this.buildNodeSet();
    const argNodes = nodes.filter(n => n.name.startsWith('Argument ') && !n.file);
    const argPattern = /^Argument \(.+?\): (.+)$/;
    const typeMapping: Record<string, string> = {
      int: 'int',
      string: 'str',
      float: 'float',
      secret: 'str',
      any: 'any'
    };

    const lines: string[] = [
      "if __name__ == '__main__':",
      '    parser = ArgumentParser()',
      "    parser.add_argument('--is_hpc_launch', default=False, type=bool)",
      `    parser.add_argument('--xircuits_filename', default=${pyStringLiteral(flowName)}, type=str)`
    ];

    for (const arg of argNodes) {
      const m = argPattern.exec(arg.name);
      if (!m) {
        continue;
      }
      const argName = m[1];
      if (arg.type === 'boolean') {
        lines.push(
          `    parser.add_argument('--${argName}', type=parse_bool, default=None, nargs='?', const=True)`
        );
      } else if (arg.type === 'any') {
        lines.push(`    parser.add_argument('--${argName}')`);
      } else {
        const pyT = typeMapping[arg.type] ?? 'str';
        lines.push(`    parser.add_argument('--${argName}', type=${pyT})`);
      }
    }

    lines.push(
      '    args, _ = parser.parse_known_args()',
      '    main(args)',
      "    print('\\nFinished Executing')"
    );
    return lines.join('\n');
  }
}
