import {
  ICompilerNode,
  ICompilerPort,
  IRawLink,
  IRawNode,
  IRawXircuitsFile
} from './types';

export class XircuitsFileParser {
  private traversedNodes: Map<string, ICompilerNode> = new Map();
  private nodes: Record<string, IRawNode> = {};
  private links: Record<string, IRawLink> = {};

  parse(xircuitsJson: string | IRawXircuitsFile): ICompilerNode[] {
    const data: IRawXircuitsFile =
      typeof xircuitsJson === 'string' ? JSON.parse(xircuitsJson) : xircuitsJson;

    this.traversedNodes = new Map();
    const nodesLayer = data.layers.find(l => l.type === 'diagram-nodes');
    const linksLayer = data.layers.find(l => l.type === 'diagram-links');
    this.nodes = (nodesLayer?.models ?? {}) as Record<string, IRawNode>;
    this.links = (linksLayer?.models ?? {}) as Record<string, IRawLink>;

    const startNodes = Object.values(this.nodes).filter(
      n => n.extras?.type === 'Start'
    );
    return startNodes.map(startNode => this.traverseNode(startNode));
  }

  private traverseNode(node: IRawNode): ICompilerNode {
    const existing = this.traversedNodes.get(node.id);
    if (existing) {
      return existing;
    }

    const compiledNode: ICompilerNode = {
      id: node.id,
      name: node.name,
      type: node.extras?.type ?? '',
      file: node.extras?.path ?? null,
      ports: []
    };
    this.traversedNodes.set(node.id, compiledNode);
    compiledNode.ports = this.traversePorts(node);
    return compiledNode;
  }

  private traversePorts(node: IRawNode): ICompilerPort[] {
    const out: ICompilerPort[] = [];

    for (const port of node.ports ?? []) {
      for (const linkId of port.links ?? []) {
        const link = this.links[linkId];
        if (!link) {
          continue;
        }
        const sourceNode = this.nodes[link.source];
        const targetNode = this.nodes[link.target];
        if (!sourceNode || !targetNode) {
          continue;
        }

        const sourcePortObj = (sourceNode.ports ?? []).find(
          p => p.id === link.sourcePort
        );
        if (!sourcePortObj) {
          continue;
        }

        const rawSourceLabel = sourcePortObj.label ?? '';
        const sourceName = sourcePortObj.name ?? '';
        const typeExtract = /^parameter-out-(.+?)-out/.exec(sourceName);
        const sourceType = typeExtract ? typeExtract[1] : 'any';

        const sourceLabel = rawSourceLabel.replace(/★/g, '');
        const targetLabel = (port.label ?? '').replace(/★/g, '');

        out.push({
          name: port.name,
          type: link.type,
          sourceType,
          varName: port.varName,
          dataType: port.dataType,
          target: this.traverseNode(targetNode),
          source: this.traverseNode(sourceNode),
          targetLabel,
          sourceLabel,
          direction: port.in ? 'in' : 'out'
        });
      }
    }

    return out;
  }
}
