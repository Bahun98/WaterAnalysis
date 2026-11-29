export type Band = '0-5 %' | '5-10 %' | '10-20 %' | '20-30 %' | '30-100 %';

export const BANDS: { name: Band; limit: number; color: string; label: string }[] = [
  { name: '0-5 %', limit: 5, color: '#B30000', label: 'First 5 % of effort' },
  { name: '5-10 %', limit: 10, color: '#E34A33', label: '5 to 10 %' },
  { name: '10-20 %', limit: 20, color: '#FC8D59', label: '10 to 20 %' },
  { name: '20-30 %', limit: 30, color: '#FDD49E', label: '20 to 30 %' },
  { name: '30-100 %', limit: 100, color: '#C5CAD3', label: 'Rest (30 to 100 %)' },
];

export const STATUSES = [
  { key: 'recorded', label: 'NDFF record of a target plant' },
  { key: 'surveyed', label: 'NDFF surveyed, no target plant' },
  { key: 'sample', label: 'No NDFF record (random sample)' },
];

export interface Piece {
  rank: number;
  id: string;
  score: number;
  band: Band;
  cumEffortPct: number;
  rankWithinKind: number;
  bandWithinKind: Band;
  kind: 'line' | 'area';
  kindLabel: string;
  waterType: string;
  board: string;
  widthClass: string;
  sizeM: number;
  lengthM: number | null;
  areaM2: number | null;
  effortM: number;
  mainDrainage: string;
  blockId: string;
  piecesRepresented: number;
  status: string;
  statusLabel: string;
  lon: number;
  lat: number;
  xRd: number;
  yRd: number;
  pdokId: string;
}

export interface Page {
  total: number;
  offset: number;
  limit: number;
  items: Piece[];
}

export interface Cutoff {
  band: string;
  cumulative: string;
  minScore: number;
  piecesInList: number;
  networkPiecesRepresented: number;
  networkEffortSharePct: number;
}

export interface Summary {
  pieces: number;
  showNdffStatus: boolean;
  bandOrder: Band[];
  bandsPooled: Record<string, number>;
  bandsWithinKind: Record<string, number>;
  kinds: Record<string, number>;
  boards: Record<string, number>;
  status: Record<string, number>;
  cutoffs: Cutoff[];
  foundAtEffort: number[];
  effortLevels: number[];
  auc: number | null;
  bounds: [number, number, number, number];
}

export interface MapProps {
  id: string;
  rank: number;
  score: number;
  band: Band;
  kind: string;
  board: string;
  status: string;
  sizeM: number;
}

export interface FeatureCollection {
  features: { geometry: { coordinates: [number, number] }; properties: MapProps }[];
}

export interface Block {
  blockId: string;
  pieces: number;
  top5: number;
  top30: number;
  meanScore: number;
  bestRank: number;
  topEffortKm: number;
  lon: number;
  lat: number;
}

export interface Filters {
  ranking: 'pooled' | 'kind';
  bands: number[];
  kind: '' | 'line' | 'area';
  boards: string[];
  statuses: string[];
  minScore: number;
  text: string;
}
