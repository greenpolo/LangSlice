const paths = {
  plus: 'M5 12h14M12 5v14',
  folder: 'M3 7V5a1 1 0 0 1 1-1h6l2 2h8a1 1 0 0 1 1 1v3M3 7v12a1 1 0 0 0 1 1h15l3-10H6L3 20',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  back: 'M20 12H4m6 6-6-6 6-6',
  down: 'm6 9 6 6 6-6',
  right: 'm9 6 6 6-6 6',
  settings: 'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  images: 'm2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  target: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 1v6m0 10v6M1 12h6m10 0h6M13 12a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
  agents: 'M13 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0M2 20v-1a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v1M16 4a4 4 0 0 1 0 8m2 2a5 5 0 0 1 4 5v1',
  check: 'm4 12 5 5L20 6',
  copy: 'M9 8h10a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H9a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1ZM4 16V4a1 1 0 0 1 1-1h10',
  edit: 'm4 16 12-12a2 2 0 0 1 3 0l1 1a2 2 0 0 1 0 3L8 20l-5 1zM14 6l4 4',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  close: 'M6 6l12 12M6 18 18 6',
  grip: 'M9 5v.5m6-.5v.5M9 12v.5m6-.5v.5M9 19v.5m6-.5v.5',
  more: 'M5.5 12h.5m5.75 0h.5m5.75 0h.5',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
};

export function Icon({ name, size = 17 }: { name: keyof typeof paths; size?: number }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth={name === 'grip' || name === 'more' ? 3 : 1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={paths[name]} />
  </svg>;
}

export function SlideStack() {
  return <svg className="slide-stack" viewBox="0 0 260 170" fill="none" stroke="currentColor"
    strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <defs>
      <linearGradient id="glass" x2="0.8" y2="1">
        <stop stopColor="currentColor" stopOpacity=".32" />
        <stop offset=".6" stopColor="currentColor" stopOpacity=".07" />
        <stop offset="1" stopColor="currentColor" stopOpacity=".23" />
      </linearGradient>
      <g id="slice">
        <rect x="-73" y="-52" width="146" height="104" rx="11" fill="var(--panel)" fillOpacity=".72" />
        <rect x="-73" y="-52" width="146" height="104" rx="11" fill="url(#glass)" />
        <path d="M-63-43h9m-9 5h5M55 42h8" />
        {[1, -1].map(side => <g key={side} transform={`scale(${side} 1)`}>
          <path d="M0-28C3-39 29-36 44-22S59 13 46 25Q40 31 35 27C30 26 27 37 18 32S10 38 1 31L0 23" fill="url(#glass)" />
          <path d="M2-23C20-31 46-17 46 3Q42 21 34 22M1-15C9-19 23-17 30-6S31 8 33 13M3-10Q17-15 22-4Q10-10 6 2T1 14M9 10Q14-4 25 5Q34 14 21 22L11 24" />
        </g>)}
      </g>
    </defs>
    {[0, 1, 2].map(i => <use key={i} href="#slice" opacity={0.4 + i * 0.3}
      transform={`translate(${174 - 44 * i} ${66 + 19 * i}) skewY(-9) scale(.91 1)`} />)}
  </svg>;
}
