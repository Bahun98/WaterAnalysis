import { DecimalPipe } from '@angular/common';
import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed, toObservable } from '@angular/core/rxjs-interop';
import { combineLatest, debounceTime, switchMap, catchError, of } from 'rxjs';
import { ApiService } from './api.service';
import { MapView } from './map-view';
import { BANDS, Block, FeatureCollection, Filters, Page, Piece, STATUSES, Summary } from './models';

type Tab = 'piece' | 'list' | 'blocks' | 'about';
const PAGE_SIZE = 25;

@Component({
  selector: 'app-root',
  imports: [DecimalPipe, MapView],
  templateUrl: './app.html',
  styleUrl: './app.css',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class App {
  private readonly api = inject(ApiService);

  readonly bands = BANDS;
  readonly statuses = STATUSES;

  readonly summary = signal<Summary | null>(null);
  readonly features = signal<FeatureCollection | null>(null);
  readonly page = signal<Page | null>(null);
  readonly blocks = signal<Block[]>([]);
  readonly selected = signal<Piece | null>(null);
  readonly selectedId = computed(() => this.selected()?.id ?? null);
  readonly error = signal<string | null>(null);
  readonly loading = signal(false);

  readonly tab = signal<Tab>('about');
  readonly offset = signal(0);
  readonly focus = signal<{ lon: number; lat: number; zoom?: number } | null>(null);
  readonly fit = signal<[number, number, number, number] | null>(null);
  readonly copied = signal(false);

  readonly filters = signal<Filters>({
    ranking: 'pooled',
    bands: [5, 10, 20, 30],
    kind: '',
    boards: [],
    statuses: [],
    minScore: 0,
    text: '',
  });

  readonly boardNames = computed(() => Object.keys(this.summary()?.boards ?? {}));
  readonly statusKeys = computed(() => (this.summary()?.showNdffStatus ? this.statuses : []));
  readonly query = computed(() =>
    this.api.query(this.filters(), this.statusKeys().length, this.boardNames().length),
  );
  readonly exportUrl = computed(() => this.api.exportUrl(this.query() + '&sort=rank'));
  readonly bandCounts = computed(() => {
    const s = this.summary();
    if (!s) return {} as Record<string, number>;
    return this.filters().ranking === 'kind' ? s.bandsWithinKind : s.bandsPooled;
  });
  readonly pages = computed(() => Math.max(1, Math.ceil((this.page()?.total ?? 0) / PAGE_SIZE)));
  readonly pageNo = computed(() => Math.floor(this.offset() / PAGE_SIZE) + 1);
  readonly found = computed(() => {
    const s = this.summary();
    return s ? s.effortLevels.map((e, i) => ({ effort: e, found: s.foundAtEffort[i] ?? 0 })) : [];
  });

  constructor() {
    this.api.summary().pipe(takeUntilDestroyed()).subscribe({
      next: (s) => this.summary.set(s),
      error: () => this.error.set('The API does not answer. Start the Spring Boot application (see README).'),
    });
    this.api.blocks().pipe(takeUntilDestroyed()).subscribe({ next: (b) => this.blocks.set(b), error: () => undefined });

    toObservable(this.query).pipe(
      debounceTime(150),
      switchMap((q) => {
        this.loading.set(true);
        return this.api.geojson(q).pipe(catchError(() => { this.error.set('Could not load pieces from the API.'); return of(null); }));
      }),
      takeUntilDestroyed(),
    ).subscribe((fc) => { this.features.set(fc); this.loading.set(false); });

    combineLatest([toObservable(this.query), toObservable(this.offset)]).pipe(
      debounceTime(150),
      switchMap(([q, o]) => this.api.page(q, o, PAGE_SIZE).pipe(catchError(() => of(null)))),
      takeUntilDestroyed(),
    ).subscribe((p) => this.page.set(p));
  }

  // filters
  private patch(p: Partial<Filters>): void {
    this.filters.update((f) => ({ ...f, ...p }));
    this.offset.set(0);
  }
  setRanking(r: 'pooled' | 'kind'): void { this.patch({ ranking: r }); }
  setKind(k: '' | 'line' | 'area'): void { this.patch({ kind: k }); }
  setText(t: string): void { this.patch({ text: t }); }
  setMinScore(v: string): void { this.patch({ minScore: Number(v) }); }
  toggleBand(limit: number): void {
    const cur = this.filters().bands;
    this.patch({ bands: cur.includes(limit) ? cur.filter((x) => x !== limit) : [...cur, limit] });
  }
  toggleBoard(b: string): void {
    const all = this.boardNames();
    const cur = this.filters().boards.length ? this.filters().boards : all;
    const next = cur.includes(b) ? cur.filter((x) => x !== b) : [...cur, b];
    this.patch({ boards: next.length === all.length ? [] : next });
  }
  boardOn(b: string): boolean {
    const cur = this.filters().boards;
    return !cur.length || cur.includes(b);
  }
  toggleStatus(key: string): void {
    const all = this.statusKeys().map((s) => s.key);
    const cur = this.filters().statuses.length ? this.filters().statuses : all;
    const next = cur.includes(key) ? cur.filter((x) => x !== key) : [...cur, key];
    this.patch({ statuses: next.length === all.length ? [] : next });
  }
  statusOn(key: string): boolean {
    const cur = this.filters().statuses;
    return !cur.length || cur.includes(key);
  }
  /** Only pieces without a recorded target plant. */
  hideRecorded(): void {
    this.patch({ statuses: ['surveyed', 'sample'] });
  }
  reset(): void {
    this.filters.set({ ranking: 'pooled', bands: [5, 10, 20, 30], kind: '', boards: [], statuses: [], minScore: 0, text: '' });
    this.offset.set(0);
  }

  // selection
  pick(id: string, zoom = true): void {
    this.api.piece(id).subscribe((p) => {
      this.selected.set(p);
      this.tab.set('piece');
      if (zoom) this.focus.set({ lon: p.lon, lat: p.lat, zoom: 16 });
    });
  }
  fitBlock(b: Block): void {
    const d = 0.03;
    this.fit.set([b.lon - d, b.lat - d / 1.6, b.lon + d, b.lat + d / 1.6]);
  }
  showBlockList(b: Block): void {
    this.patch({ text: b.blockId });
    this.fitBlock(b);
    this.tab.set('list');
  }
  zoomToShown(): void {
    const fs = this.features()?.features ?? [];
    if (!fs.length) return;
    let minLon = 180, minLat = 90, maxLon = -180, maxLat = -90;
    for (const f of fs) {
      const [lon, lat] = f.geometry.coordinates;
      minLon = Math.min(minLon, lon); maxLon = Math.max(maxLon, lon);
      minLat = Math.min(minLat, lat); maxLat = Math.max(maxLat, lat);
    }
    this.fit.set([minLon, minLat, maxLon, maxLat]);
  }
  next(): void { if (this.pageNo() < this.pages()) this.offset.update((o) => o + PAGE_SIZE); }
  prev(): void { this.offset.update((o) => Math.max(0, o - PAGE_SIZE)); }
  setTab(t: Tab): void { this.tab.set(t); }

  rankOf(p: Piece): number { return this.filters().ranking === 'kind' ? p.rankWithinKind : p.rank; }
  bandOf(p: Piece): string { return this.filters().ranking === 'kind' ? p.bandWithinKind : p.band; }
  colorOf(band: string): string { return BANDS.find((b) => b.name === band)?.color ?? '#999'; }
  statusShort(key: string): string {
    return ({ recorded: 'recorded', surveyed: 'surveyed, none', sample: 'random sample', hidden: '' } as Record<string, string>)[key] ?? key;
  }
  mapsUrl(p: Piece): string { return `https://www.google.com/maps/search/?api=1&query=${p.lat},${p.lon}`; }
  osmUrl(p: Piece): string { return `https://www.openstreetmap.org/?mlat=${p.lat}&mlon=${p.lon}#map=17/${p.lat}/${p.lon}`; }

  async copyCoords(p: Piece): Promise<void> {
    try {
      await navigator.clipboard.writeText(`${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}`);
      this.copied.set(true);
      setTimeout(() => this.copied.set(false), 1500);
    } catch {
      this.copied.set(false);
    }
  }
}
