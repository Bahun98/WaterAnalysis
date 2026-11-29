import { ChangeDetectionStrategy, Component, ElementRef, OnDestroy, afterNextRender, effect, input, output, viewChild } from '@angular/core';
import * as L from 'leaflet';
import { BANDS, FeatureCollection } from './models';

// OpenStreetMap tiles (needs internet)
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const TILE_ATTRIBUTION = '&copy; OpenStreetMap contributors';
const COLORS = Object.fromEntries(BANDS.map((b) => [b.name, b.color]));

@Component({
  selector: 'app-map-view',
  template: '<div #host class="map-host"></div>',
  styles: ':host{display:block;height:100%} .map-host{height:100%;width:100%}',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class MapView implements OnDestroy {
  readonly features = input.required<FeatureCollection | null>();
  readonly selectedId = input<string | null>(null);
  readonly focus = input<{ lon: number; lat: number; zoom?: number } | null>(null);
  readonly fitBounds = input<[number, number, number, number] | null>(null);
  readonly picked = output<string>();

  private readonly host = viewChild.required<ElementRef<HTMLDivElement>>('host');
  private map?: L.Map;
  private layer?: L.LayerGroup;
  private ring?: L.CircleMarker;
  private ready = false;
  private fitted = false;
  private markers = new Map<string, L.CircleMarker>();

  constructor() {
    afterNextRender(() => {
      this.map = L.map(this.host().nativeElement, { preferCanvas: true, zoomControl: true }).setView([51.5, 5.5], 9);
      L.tileLayer(TILE_URL, { maxZoom: 19, attribution: TILE_ATTRIBUTION }).addTo(this.map);
      this.layer = L.layerGroup().addTo(this.map);
      this.ready = true;
      this.draw();
      this.moveRing();
    });

    effect(() => {
      this.features();
      if (this.ready) this.draw();
    });
    effect(() => {
      this.selectedId();
      if (this.ready) this.moveRing();
    });
    effect(() => {
      const f = this.focus();
      if (this.ready && f) this.map!.flyTo([f.lat, f.lon], f.zoom ?? 15, { duration: 0.6 });
    });
    effect(() => {
      const b = this.fitBounds();
      if (this.ready && b) this.map!.fitBounds([[b[1], b[0]], [b[3], b[2]]], { padding: [24, 24] });
    });
  }

  private draw(): void {
    const fc = this.features();
    this.layer!.clearLayers();
    this.markers.clear();
    if (!fc) return;
    const sel = this.selectedId();
    for (const f of fc.features) {
      const p = f.properties;
      const [lon, lat] = f.geometry.coordinates;
      const recorded = p.status === 'recorded';
      const m = L.circleMarker([lat, lon], {
        radius: p.kind === 'area' ? 6 : 5,
        fillColor: COLORS[p.band] ?? '#999',
        fillOpacity: 0.9,
        color: recorded ? '#111' : '#ffffff',
        weight: recorded ? 2 : 0.8,
      });
      m.bindTooltip(`#${p.rank} · ${p.id} · score ${p.score.toFixed(2)}`, { sticky: true });
      m.on('click', () => this.picked.emit(p.id));
      m.addTo(this.layer!);
      this.markers.set(p.id, m);
    }
    if (!this.fitted && fc.features.length) {
      const pts = fc.features.map((f) => L.latLng(f.geometry.coordinates[1], f.geometry.coordinates[0]));
      this.map!.fitBounds(L.latLngBounds(pts), { padding: [24, 24] });
      this.fitted = true;
    }
    if (sel) this.moveRing();
  }

  private moveRing(): void {
    this.ring?.remove();
    this.ring = undefined;
    const id = this.selectedId();
    if (!id) return;
    const m = this.markers.get(id);
    if (!m) return;
    this.ring = L.circleMarker(m.getLatLng(), { radius: 12, color: '#0b5fff', weight: 3, fill: false, interactive: false }).addTo(this.map!);
  }

  ngOnDestroy(): void {
    this.map?.remove();
  }
}
