export const DYNAMIC_PORTS = ['dynalist', 'dynatuple'] as const;

export interface ICompilerPort {
  name: string;
  type: string;
  sourceType: string;
  dataType: string;
  varName: string;
  target: ICompilerNode;
  source: ICompilerNode;
  targetLabel: string;
  sourceLabel: string;
  direction: 'in' | 'out';
}

export interface ICompilerNode {
  id: string;
  name: string;
  type: string;
  file?: string | null;
  ports: ICompilerPort[];
}

export interface IRawPort {
  id: string;
  name: string;
  label: string;
  in: boolean;
  links: string[];
  varName: string;
  dataType: string;
}

export interface IRawNode {
  id: string;
  name: string;
  ports: IRawPort[];
  extras?: {
    type?: string;
    path?: string;
    [key: string]: any;
  };
}

export interface IRawLink {
  id: string;
  type: string;
  source: string;
  sourcePort: string;
  target: string;
  targetPort: string;
}

export interface IRawLayer {
  type: string;
  models?: Record<string, any>;
}

export interface IRawXircuitsFile {
  layers: IRawLayer[];
}
