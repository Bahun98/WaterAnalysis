import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { Block, FeatureCollection, Filters, Page, Piece, Summary } from './models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  /** Query string shared by the map, the list and the CSV export. Empty filters are left out. */
  query(f: Filters, allStatuses: number, allBoards: number): string {
    const p = new URLSearchParams();
    p.set('ranking', f.ranking);
    if (f.bands.length) p.set('bands', f.bands.join(','));
    if (f.kind) p.set('kind', f.kind);
    if (f.boards.length && f.boards.length < allBoards) p.set('board', f.boards.join(','));
    if (f.statuses.length && f.statuses.length < allStatuses) p.set('status', f.statuses.join(','));
    if (f.minScore > 0) p.set('minScore', String(f.minScore));
    if (f.text.trim()) p.set('q', f.text.trim());
    return p.toString();
  }

  summary(): Observable<Summary> {
    return this.http.get<Summary>('/api/summary');
  }

  geojson(query: string): Observable<FeatureCollection> {
    return this.http.get<FeatureCollection>('/api/pieces.geojson?' + query);
  }

  page(query: string, offset: number, limit: number): Observable<Page> {
    return this.http.get<Page>(`/api/pieces?${query}&offset=${offset}&limit=${limit}`);
  }

  piece(id: string): Observable<Piece> {
    return this.http.get<Piece>('/api/pieces/' + encodeURIComponent(id));
  }

  blocks(): Observable<Block[]> {
    return this.http.get<Block[]>('/api/blocks');
  }

  exportUrl(query: string): string {
    return '/api/export.csv?' + query;
  }
}
