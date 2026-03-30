import { useState, useCallback, useRef, useEffect } from "react";

// ─── Linear Algebra Helpers ───────────────────────────────────────
function mean(arr) { return arr.reduce((a,b) => a+b, 0) / arr.length; }
function std(arr) { const m = mean(arr); return Math.sqrt(arr.reduce((a,b) => a + (b-m)**2, 0) / (arr.length - 1)); }

function standardize(matrix) {
  const n = matrix.length, p = matrix[0].length;
  const means = [], stds = [];
  for (let j = 0; j < p; j++) {
    const col = matrix.map(r => r[j]);
    means.push(mean(col));
    stds.push(std(col));
  }
  return {
    data: matrix.map(r => r.map((v, j) => stds[j] === 0 ? 0 : (v - means[j]) / stds[j])),
    means, stds
  };
}

function center(matrix) {
  const p = matrix[0].length;
  const means = [];
  for (let j = 0; j < p; j++) means.push(mean(matrix.map(r => r[j])));
  return {
    data: matrix.map(r => r.map((v, j) => v - means[j])),
    means
  };
}

function corrMatrix(X) {
  const n = X.length, p = X[0].length;
  const C = Array.from({length: p}, () => Array(p).fill(0));
  for (let i = 0; i < p; i++)
    for (let j = i; j < p; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += X[k][i] * X[k][j];
      C[i][j] = C[j][i] = s / (n - 1);
    }
  return C;
}

function covMatrix(X) {
  return corrMatrix(X);
}

// Jacobi eigendecomposition for symmetric matrices
function eigenDecomposition(A) {
  const n = A.length;
  let S = A.map(r => [...r]);
  let V = Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => i === j ? 1 : 0));
  
  for (let iter = 0; iter < 100; iter++) {
    let maxVal = 0, p = 0, q = 1;
    for (let i = 0; i < n; i++)
      for (let j = i+1; j < n; j++)
        if (Math.abs(S[i][j]) > maxVal) { maxVal = Math.abs(S[i][j]); p = i; q = j; }
    if (maxVal < 1e-10) break;
    
    const theta = 0.5 * Math.atan2(2 * S[p][q], S[p][p] - S[q][q]);
    const c = Math.cos(theta), s = Math.sin(theta);
    
    const Sp = S.map(r => [...r]);
    for (let i = 0; i < n; i++) {
      Sp[i][p] = c * S[i][p] + s * S[i][q];
      Sp[i][q] = -s * S[i][p] + c * S[i][q];
    }
    for (let j = 0; j < n; j++) {
      S[p][j] = c * Sp[p][j] + s * Sp[q][j];
      S[q][j] = -s * Sp[p][j] + c * Sp[q][j];
    }
    S[p][q] = S[q][p] = 0;
    
    const Vp = V.map(r => [...r]);
    for (let i = 0; i < n; i++) {
      V[i][p] = c * Vp[i][p] + s * Vp[i][q];
      V[i][q] = -s * Vp[i][p] + c * Vp[i][q];
    }
  }
  
  const eigenvalues = S.map((_, i) => S[i][i]);
  const indices = eigenvalues.map((v, i) => i).sort((a, b) => eigenvalues[b] - eigenvalues[a]);
  
  return {
    values: indices.map(i => Math.max(0, eigenvalues[i])),
    vectors: indices.map(i => V.map(r => r[i]))
  };
}

function computePCA(matrix, varNames, obsNames, scaling = "standardize") {
  const n = matrix.length, p = matrix[0].length;
  let processed, covMat;
  
  if (scaling === "standardize") {
    const st = standardize(matrix);
    processed = st.data;
    covMat = corrMatrix(processed);
  } else {
    const ct = center(matrix);
    processed = ct.data;
    covMat = covMatrix(processed);
  }
  
  const eigen = eigenDecomposition(covMat);
  const totalVar = eigen.values.reduce((a, b) => a + b, 0);
  
  // Scores: T = X * V
  const scores = processed.map(row =>
    eigen.vectors[0].map((_, comp) =>
      row.reduce((s, v, j) => s + v * eigen.vectors[comp][j], 0)
    )
  );
  
  // Loadings
  const loadings = eigen.vectors.map(v => [...v]);
  
  // Correlation circle coords: loading * sqrt(eigenvalue)
  const corrCircle = loadings.map((l, comp) =>
    l.map((val, j) => val * Math.sqrt(eigen.values[comp]))
  );
  
  // Contributions (CTR) obs to comp
  const contributions = scores.map((s, i) =>
    s.map((val, comp) => (val * val / n) / eigen.values[comp] * 100)
  );
  
  // cos2
  const cos2 = scores.map((s) => {
    const d2 = s.reduce((a, v) => a + v * v, 0);
    return s.map(v => d2 === 0 ? 0 : (v * v) / d2);
  });
  
  // Q2 / DModX (simplified) – residual distance
  const dmodx = scores.map((s, i) => {
    const reconstructed = processed[i].map((_, j) =>
      s.reduce((sum, sc, comp) => sum + sc * loadings[comp][j], 0)
    );
    return Math.sqrt(processed[i].reduce((sum, v, j) => sum + (v - reconstructed[j]) ** 2, 0));
  });
  
  // T2 Hotelling
  const t2 = scores.map(s =>
    s.reduce((sum, v, comp) => sum + (eigen.values[comp] > 0 ? v * v / eigen.values[comp] : 0), 0)
  );
  
  return {
    eigenvalues: eigen.values,
    explainedVar: eigen.values.map(v => v / totalVar * 100),
    cumVar: eigen.values.reduce((acc, v, i) => {
      const prev = i > 0 ? acc[i-1] : 0;
      acc.push(prev + v / totalVar * 100);
      return acc;
    }, []),
    scores, loadings, corrCircle, contributions, cos2, dmodx, t2,
    varNames, obsNames, nComp: p
  };
}

// ─── CSV Parser ──────────────────────────────────────────────────
function parseCSV(text, separator = "auto") {
  const lines = text.trim().split(/\r?\n/).filter(l => l.trim());
  if (lines.length < 2) return null;
  
  if (separator === "auto") {
    const first = lines[0];
    const semiCount = (first.match(/;/g) || []).length;
    const commaCount = (first.match(/,/g) || []).length;
    const tabCount = (first.match(/\t/g) || []).length;
    separator = tabCount > commaCount && tabCount > semiCount ? "\t" : semiCount > commaCount ? ";" : ",";
  }
  
  const rows = lines.map(l => l.split(separator).map(c => c.trim().replace(/^"|"$/g, '')));
  const header = rows[0];
  const data = rows.slice(1);
  
  // Detect numeric cols
  const numericCols = [];
  const labelCol = isNaN(parseFloat(data[0]?.[0])) ? 0 : -1;
  
  for (let j = (labelCol >= 0 ? 1 : 0); j < header.length; j++) {
    const vals = data.map(r => r[j]);
    if (vals.every(v => v === '' || !isNaN(parseFloat(v)))) numericCols.push(j);
  }
  
  const obsNames = labelCol >= 0 ? data.map(r => r[0]) : data.map((_, i) => `Obs ${i+1}`);
  const varNames = numericCols.map(j => header[j]);
  const matrix = data.map(r => numericCols.map(j => parseFloat(r[j]) || 0));
  
  // Detect group column (first non-numeric after label)
  let groupCol = -1;
  for (let j = (labelCol >= 0 ? 1 : 0); j < header.length; j++) {
    if (!numericCols.includes(j)) {
      const vals = data.map(r => r[j]).filter(v => v);
      if (vals.length > 0) { groupCol = j; break; }
    }
  }
  const groups = groupCol >= 0 ? data.map(r => r[groupCol]) : null;
  const groupName = groupCol >= 0 ? header[groupCol] : null;
  
  return { matrix, varNames, obsNames, groups, groupName };
}

// ─── Demo Data ───────────────────────────────────────────────────
const DEMO_DATA = `Observation;Groupe;pH;Temperature;Pression;Densite;Viscosite;Conductivite
E1;A;7.2;25.1;101.3;1.02;0.89;4.5
E2;A;6.8;24.5;100.8;1.01;0.92;4.2
E3;A;7.5;26.3;102.1;1.03;0.85;4.8
E4;B;5.1;30.2;98.5;0.98;1.25;6.1
E5;B;5.4;31.0;99.1;0.97;1.18;5.8
E6;B;4.9;29.8;97.8;0.96;1.30;6.4
E7;C;8.1;20.5;105.2;1.06;0.72;3.2
E8;C;8.4;19.8;106.1;1.07;0.68;3.0
E9;C;7.9;21.2;104.5;1.05;0.75;3.5
E10;A;7.0;25.8;101.0;1.02;0.88;4.6
E11;B;5.2;30.5;98.2;0.97;1.22;6.0
E12;C;8.2;20.0;105.8;1.06;0.70;3.1
E13;A;6.9;24.9;100.5;1.01;0.91;4.3
E14;B;5.6;31.5;99.5;0.99;1.15;5.5
E15;C;8.0;21.0;104.8;1.05;0.74;3.4
E16;A;7.3;25.5;101.5;1.03;0.87;4.7
E17;B;5.0;29.5;97.5;0.96;1.28;6.3
E18;C;8.5;19.5;106.5;1.08;0.66;2.9
E19;A;7.1;26.0;101.8;1.02;0.86;4.4
E20;B;5.3;30.8;98.8;0.98;1.20;5.9`;

// ─── Color Palettes ──────────────────────────────────────────────
const PALETTE = [
  "#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261",
  "#6A4C93", "#1982C4", "#8AC926", "#FF595E", "#6D6875"
];

// ─── SVG Plot Components ─────────────────────────────────────────
function ScreePlot({ eigenvalues, explainedVar, cumVar, width = 500, height = 300 }) {
  const m = { t: 30, r: 50, b: 50, l: 60 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const n = eigenvalues.length;
  const barW = Math.min(40, w / n * 0.6);
  const maxEig = Math.max(...eigenvalues) * 1.1;
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      <defs>
        <linearGradient id="barGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#457B9D" />
          <stop offset="100%" stopColor="#1D3557" />
        </linearGradient>
      </defs>
      {/* Grid */}
      {[0, 25, 50, 75, 100].map(v => (
        <g key={v}>
          <line x1={m.l} y1={m.t + h - v/100*h} x2={m.l+w} y2={m.t + h - v/100*h}
            stroke="#e2e8f0" strokeWidth="0.5" strokeDasharray="3,3" />
          <text x={width - m.r + 5} y={m.t + h - v/100*h + 4} fill="#94a3b8" fontSize="9">{v}%</text>
        </g>
      ))}
      {/* Bars */}
      {eigenvalues.map((ev, i) => {
        const x = m.l + (i + 0.5) * (w / n) - barW / 2;
        const bh = (ev / maxEig) * h;
        return (
          <g key={i}>
            <rect x={x} y={m.t + h - bh} width={barW} height={bh} fill="url(#barGrad)" rx="3" opacity="0.9">
              <title>{`PC${i+1}: λ=${ev.toFixed(3)} (${explainedVar[i].toFixed(1)}%)`}</title>
            </rect>
            <text x={x + barW/2} y={m.t + h - bh - 5} textAnchor="middle" fill="#475569" fontSize="8" fontWeight="600">
              {explainedVar[i].toFixed(1)}%
            </text>
            <text x={x + barW/2} y={m.t + h + 15} textAnchor="middle" fill="#64748b" fontSize="9">PC{i+1}</text>
          </g>
        );
      })}
      {/* Cumulative line */}
      <polyline
        points={cumVar.map((v, i) => `${m.l + (i + 0.5) * (w / n)},${m.t + h - v/100*h}`).join(' ')}
        fill="none" stroke="#E63946" strokeWidth="2" strokeLinejoin="round"
      />
      {cumVar.map((v, i) => (
        <circle key={i} cx={m.l + (i + 0.5) * (w / n)} cy={m.t + h - v/100*h} r="3.5" fill="#E63946" stroke="#fff" strokeWidth="1.5" />
      ))}
      {/* Kaiser line */}
      {maxEig >= 1 && (
        <line x1={m.l} y1={m.t + h - (1/maxEig)*h} x2={m.l+w} y2={m.t + h - (1/maxEig)*h}
          stroke="#E63946" strokeWidth="1" strokeDasharray="5,3" opacity="0.6" />
      )}
      <text x={m.l} y={m.t - 8} fill="#334155" fontSize="11" fontWeight="700">Éboulis des valeurs propres (Scree Plot)</text>
      <text x={m.l + w/2} y={height - 5} textAnchor="middle" fill="#64748b" fontSize="9">Composantes</text>
      <text x={12} y={m.t + h/2} textAnchor="middle" fill="#64748b" fontSize="9" transform={`rotate(-90,12,${m.t+h/2})`}>Valeur propre</text>
    </svg>
  );
}

function ScorePlot({ pca, pcX = 0, pcY = 1, groups, width = 520, height = 420, showLabels = true, showEllipses = true }) {
  const m = { t: 35, r: 30, b: 50, l: 55 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const sx = pca.scores.map(s => s[pcX]);
  const sy = pca.scores.map(s => s[pcY]);
  const maxAbs = v => Math.max(Math.abs(Math.min(...v)), Math.abs(Math.max(...v))) * 1.2 || 1;
  const rangeX = maxAbs(sx), rangeY = maxAbs(sy);
  const toX = v => m.l + (v / rangeX * 0.5 + 0.5) * w;
  const toY = v => m.t + (1 - (v / rangeY * 0.5 + 0.5)) * h;
  
  const uniqueGroups = groups ? [...new Set(groups)] : [];
  const getColor = i => PALETTE[i % PALETTE.length];
  
  // Confidence ellipses (95%)
  const ellipses = [];
  if (showEllipses && groups) {
    uniqueGroups.forEach((g, gi) => {
      const idx = groups.map((gr, i) => gr === g ? i : -1).filter(i => i >= 0);
      if (idx.length < 3) return;
      const gx = idx.map(i => sx[i]), gy = idx.map(i => sy[i]);
      const mx = mean(gx), my = mean(gy);
      const vx = gx.reduce((a, v) => a + (v-mx)**2, 0) / (idx.length-1);
      const vy = gy.reduce((a, v) => a + (v-my)**2, 0) / (idx.length-1);
      const cov = gx.reduce((a, v, i) => a + (v-mx)*(gy[i]-my), 0) / (idx.length-1);
      const chi2_95 = 5.991;
      const trace = vx + vy, det = vx*vy - cov*cov;
      const l1 = trace/2 + Math.sqrt(Math.max(0, trace*trace/4 - det));
      const l2 = trace/2 - Math.sqrt(Math.max(0, trace*trace/4 - det));
      const angle = cov === 0 ? 0 : Math.atan2(l1 - vx, cov) * 180 / Math.PI;
      const rx = Math.sqrt(chi2_95 * Math.max(0, l1)) * (w / (2*rangeX));
      const ry = Math.sqrt(chi2_95 * Math.max(0, l2)) * (h / (2*rangeY));
      ellipses.push({ cx: toX(mx), cy: toY(my), rx, ry, angle, color: getColor(gi), label: g });
    });
  }
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      {/* Grid */}
      <line x1={toX(0)} y1={m.t} x2={toX(0)} y2={m.t+h} stroke="#cbd5e1" strokeWidth="0.5" />
      <line x1={m.l} y1={toY(0)} x2={m.l+w} y2={toY(0)} stroke="#cbd5e1" strokeWidth="0.5" />
      {/* Ellipses */}
      {ellipses.map((e, i) => (
        <ellipse key={i} cx={e.cx} cy={e.cy} rx={e.rx} ry={e.ry}
          transform={`rotate(${-e.angle},${e.cx},${e.cy})`}
          fill={e.color} fillOpacity="0.08" stroke={e.color} strokeWidth="1.5" strokeDasharray="4,2" />
      ))}
      {/* Points */}
      {pca.scores.map((s, i) => {
        const gi = groups ? uniqueGroups.indexOf(groups[i]) : 0;
        const color = groups ? getColor(gi) : "#457B9D";
        return (
          <g key={i}>
            <circle cx={toX(s[pcX])} cy={toY(s[pcY])} r="5" fill={color} fillOpacity="0.8" stroke="#fff" strokeWidth="1">
              <title>{`${pca.obsNames[i]}: (${s[pcX].toFixed(2)}, ${s[pcY].toFixed(2)})`}</title>
            </circle>
            {showLabels && (
              <text x={toX(s[pcX])+7} y={toY(s[pcY])-5} fill="#334155" fontSize="8" fontWeight="500">{pca.obsNames[i]}</text>
            )}
          </g>
        );
      })}
      {/* Legend */}
      {groups && uniqueGroups.map((g, i) => (
        <g key={i} transform={`translate(${m.l + 10}, ${m.t + 10 + i * 16})`}>
          <rect width="10" height="10" rx="2" fill={getColor(i)} />
          <text x="14" y="9" fill="#475569" fontSize="9" fontWeight="500">{g}</text>
        </g>
      ))}
      {/* Axes labels */}
      <text x={m.l + w/2} y={height - 8} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600">
        PC{pcX+1} ({pca.explainedVar[pcX].toFixed(1)}%)
      </text>
      <text x={14} y={m.t + h/2} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600"
        transform={`rotate(-90,14,${m.t+h/2})`}>
        PC{pcY+1} ({pca.explainedVar[pcY].toFixed(1)}%)
      </text>
      <text x={m.l} y={m.t - 10} fill="#334155" fontSize="11" fontWeight="700">Score Plot — PC{pcX+1} vs PC{pcY+1}</text>
    </svg>
  );
}

function LoadingPlot({ pca, pcX = 0, pcY = 1, useCorr = true, width = 460, height = 420 }) {
  const m = { t: 35, r: 30, b: 50, l: 55 };
  const w = width - m.l - m.r, hh = height - m.t - m.b;
  const data = useCorr ? pca.corrCircle : pca.loadings;
  const vals = data.map((comp, ci) => pca.varNames.map((_, vi) => [ci === pcX ? comp[vi] : 0, ci === pcY ? comp[vi] : 0]));
  
  const coords = pca.varNames.map((_, vi) => [
    useCorr ? pca.corrCircle[pcX][vi] : pca.loadings[pcX][vi],
    useCorr ? pca.corrCircle[pcY][vi] : pca.loadings[pcY][vi]
  ]);
  
  const maxR = useCorr ? 1.05 : Math.max(...coords.flat().map(Math.abs)) * 1.2 || 1;
  const toX = v => m.l + (v / maxR * 0.5 + 0.5) * w;
  const toY = v => m.t + (1 - (v / maxR * 0.5 + 0.5)) * hh;
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      <defs>
        <marker id="arrowhead" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#1D3557" />
        </marker>
      </defs>
      {/* Circle */}
      {useCorr && <circle cx={toX(0)} cy={toY(0)} r={w/2} fill="none" stroke="#94a3b8" strokeWidth="1" strokeDasharray="4,2" />}
      {useCorr && <circle cx={toX(0)} cy={toY(0)} r={w/2 * 0.7071} fill="none" stroke="#e2e8f0" strokeWidth="0.5" strokeDasharray="2,2" />}
      <line x1={toX(-maxR)} y1={toY(0)} x2={toX(maxR)} y2={toY(0)} stroke="#cbd5e1" strokeWidth="0.5" />
      <line x1={toX(0)} y1={toY(-maxR)} x2={toX(0)} y2={toY(maxR)} stroke="#cbd5e1" strokeWidth="0.5" />
      {/* Arrows */}
      {coords.map(([cx, cy], i) => (
        <g key={i}>
          <line x1={toX(0)} y1={toY(0)} x2={toX(cx)} y2={toY(cy)}
            stroke="#1D3557" strokeWidth="1.5" markerEnd="url(#arrowhead)" />
          <text x={toX(cx) + (cx > 0 ? 6 : -6)} y={toY(cy) - 6}
            textAnchor={cx > 0 ? "start" : "end"} fill="#E63946" fontSize="9" fontWeight="700">
            {pca.varNames[i]}
          </text>
        </g>
      ))}
      <text x={m.l + w/2} y={height - 8} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600">
        PC{pcX+1} ({pca.explainedVar[pcX].toFixed(1)}%)
      </text>
      <text x={14} y={m.t + hh/2} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600"
        transform={`rotate(-90,14,${m.t+hh/2})`}>
        PC{pcY+1} ({pca.explainedVar[pcY].toFixed(1)}%)
      </text>
      <text x={m.l} y={m.t - 10} fill="#334155" fontSize="11" fontWeight="700">
        {useCorr ? "Cercle des corrélations" : "Loading Plot"} — PC{pcX+1} vs PC{pcY+1}
      </text>
    </svg>
  );
}

function BiPlot({ pca, pcX = 0, pcY = 1, groups, width = 540, height = 450, showLabels = true }) {
  const m = { t: 35, r: 30, b: 50, l: 55 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const sx = pca.scores.map(s => s[pcX]), sy = pca.scores.map(s => s[pcY]);
  const maxS = Math.max(
    Math.max(...sx.map(Math.abs)),
    Math.max(...sy.map(Math.abs))
  ) * 1.3 || 1;
  
  const coords = pca.varNames.map((_, vi) => [pca.loadings[pcX][vi], pca.loadings[pcY][vi]]);
  const maxL = Math.max(...coords.flat().map(Math.abs)) * 1.2 || 1;
  const scaleFactor = maxS / maxL;
  
  const toX = v => m.l + (v / maxS * 0.5 + 0.5) * w;
  const toY = v => m.t + (1 - (v / maxS * 0.5 + 0.5)) * h;
  const uniqueGroups = groups ? [...new Set(groups)] : [];
  const getColor = i => PALETTE[i % PALETTE.length];
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      <defs>
        <marker id="biarrow" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#E63946" />
        </marker>
      </defs>
      <line x1={toX(0)} y1={m.t} x2={toX(0)} y2={m.t+h} stroke="#e2e8f0" strokeWidth="0.5" />
      <line x1={m.l} y1={toY(0)} x2={m.l+w} y2={toY(0)} stroke="#e2e8f0" strokeWidth="0.5" />
      {/* Scores */}
      {pca.scores.map((s, i) => {
        const gi = groups ? uniqueGroups.indexOf(groups[i]) : 0;
        return (
          <g key={`s${i}`}>
            <circle cx={toX(s[pcX])} cy={toY(s[pcY])} r="4.5" fill={groups ? getColor(gi) : "#457B9D"} fillOpacity="0.75" stroke="#fff" strokeWidth="0.8">
              <title>{pca.obsNames[i]}</title>
            </circle>
            {showLabels && <text x={toX(s[pcX])+6} y={toY(s[pcY])-4} fill="#64748b" fontSize="7">{pca.obsNames[i]}</text>}
          </g>
        );
      })}
      {/* Loadings */}
      {coords.map(([cx, cy], i) => (
        <g key={`l${i}`}>
          <line x1={toX(0)} y1={toY(0)} x2={toX(cx*scaleFactor)} y2={toY(cy*scaleFactor)}
            stroke="#E63946" strokeWidth="1.5" markerEnd="url(#biarrow)" opacity="0.8" />
          <text x={toX(cx*scaleFactor) + (cx > 0 ? 5 : -5)} y={toY(cy*scaleFactor) - 5}
            textAnchor={cx > 0 ? "start" : "end"} fill="#E63946" fontSize="9" fontWeight="700">
            {pca.varNames[i]}
          </text>
        </g>
      ))}
      {groups && uniqueGroups.map((g, i) => (
        <g key={i} transform={`translate(${m.l + 10}, ${m.t + 10 + i * 16})`}>
          <rect width="10" height="10" rx="2" fill={getColor(i)} />
          <text x="14" y="9" fill="#475569" fontSize="9">{g}</text>
        </g>
      ))}
      <text x={m.l + w/2} y={height - 8} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600">PC{pcX+1} ({pca.explainedVar[pcX].toFixed(1)}%)</text>
      <text x={14} y={m.t+h/2} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600" transform={`rotate(-90,14,${m.t+h/2})`}>PC{pcY+1} ({pca.explainedVar[pcY].toFixed(1)}%)</text>
      <text x={m.l} y={m.t - 10} fill="#334155" fontSize="11" fontWeight="700">Biplot — PC{pcX+1} vs PC{pcY+1}</text>
    </svg>
  );
}

function ContribBar({ pca, pc = 0, type = "obs", width = 500, height = 280 }) {
  const m = { t: 30, r: 20, b: 60, l: 50 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const isObs = type === "obs";
  const labels = isObs ? pca.obsNames : pca.varNames;
  const values = isObs
    ? pca.contributions.map(c => c[pc])
    : pca.loadings[pc].map((l, j) => l * l / pca.eigenvalues[pc] * pca.eigenvalues.reduce((a,b)=>a+b,0) / pca.varNames.length * 100);
  
  const n = values.length;
  const maxV = Math.max(...values) * 1.15;
  const barW = Math.min(25, w / n * 0.7);
  const threshold = 100 / n;
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      <line x1={m.l} y1={m.t + h - threshold/maxV*h} x2={m.l+w} y2={m.t + h - threshold/maxV*h}
        stroke="#E63946" strokeWidth="0.8" strokeDasharray="4,2" opacity="0.6" />
      {values.map((v, i) => {
        const x = m.l + (i + 0.5) * (w / n) - barW / 2;
        const bh = (v / maxV) * h;
        return (
          <g key={i}>
            <rect x={x} y={m.t+h-bh} width={barW} height={bh} fill={v >= threshold ? "#457B9D" : "#94a3b8"} rx="2" opacity="0.85">
              <title>{`${labels[i]}: ${v.toFixed(2)}%`}</title>
            </rect>
            <text x={x+barW/2} y={m.t+h+10} textAnchor="end" fill="#475569" fontSize="7"
              transform={`rotate(-45,${x+barW/2},${m.t+h+10})`}>{labels[i]}</text>
          </g>
        );
      })}
      <text x={m.l} y={m.t-8} fill="#334155" fontSize="10" fontWeight="700">
        Contributions {isObs ? "des observations" : "des variables"} — PC{pc+1}
      </text>
    </svg>
  );
}

function Cos2Heatmap({ pca, width = 500, height = 280 }) {
  const nComp = Math.min(pca.nComp, 5);
  const m = { t: 30, r: 20, b: 30, l: 80 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const cellW = w / nComp, cellH = Math.min(22, h / pca.varNames.length);
  
  const getLoadingCos2 = (vi, ci) => {
    const l = pca.loadings[ci][vi];
    return l * l;
  };
  
  const colorScale = v => {
    const t = Math.min(1, v);
    const r = Math.round(255 - t * (255 - 29));
    const g = Math.round(255 - t * (255 - 53));
    const b = Math.round(255 - t * (255 - 87));
    return `rgb(${r},${g},${b})`;
  };
  
  return (
    <svg viewBox={`0 0 ${width} ${m.t + pca.varNames.length * cellH + m.b}`} className="w-full">
      {pca.varNames.map((v, vi) => (
        <g key={vi}>
          <text x={m.l - 5} y={m.t + vi * cellH + cellH/2 + 3} textAnchor="end" fill="#475569" fontSize="9">{v}</text>
          {Array.from({length: nComp}, (_, ci) => {
            const val = getLoadingCos2(vi, ci);
            return (
              <g key={ci}>
                <rect x={m.l + ci * cellW} y={m.t + vi * cellH} width={cellW - 1} height={cellH - 1}
                  fill={colorScale(val)} rx="2">
                  <title>{`${v} × PC${ci+1}: ${val.toFixed(3)}`}</title>
                </rect>
                <text x={m.l + ci * cellW + cellW/2} y={m.t + vi * cellH + cellH/2 + 3}
                  textAnchor="middle" fill={val > 0.5 ? "#fff" : "#334155"} fontSize="8">{val.toFixed(2)}</text>
              </g>
            );
          })}
        </g>
      ))}
      {Array.from({length: nComp}, (_, ci) => (
        <text key={ci} x={m.l + ci * cellW + cellW/2} y={m.t - 6} textAnchor="middle" fill="#475569" fontSize="9" fontWeight="600">PC{ci+1}</text>
      ))}
      <text x={m.l} y={m.t - 20} fill="#334155" fontSize="10" fontWeight="700">Qualité de représentation (cos²) des variables</text>
    </svg>
  );
}

function DiagnosticPlot({ pca, width = 500, height = 300 }) {
  const m = { t: 30, r: 30, b: 50, l: 60 };
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const maxT2 = Math.max(...pca.t2) * 1.2;
  const maxD = Math.max(...pca.dmodx) * 1.2;
  const toX = v => m.l + (v / maxT2) * w;
  const toY = v => m.t + h - (v / maxD) * h;
  
  // Thresholds (simplified)
  const t2Thresh = pca.nComp * 2;
  const dThresh = mean(pca.dmodx) + 2 * std(pca.dmodx);
  
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{maxHeight: height}}>
      {t2Thresh < maxT2 && <line x1={toX(t2Thresh)} y1={m.t} x2={toX(t2Thresh)} y2={m.t+h} stroke="#E63946" strokeWidth="1" strokeDasharray="4,2" opacity="0.5" />}
      {dThresh < maxD && <line x1={m.l} y1={toY(dThresh)} x2={m.l+w} y2={toY(dThresh)} stroke="#E63946" strokeWidth="1" strokeDasharray="4,2" opacity="0.5" />}
      {pca.t2.map((t, i) => {
        const outlier = t > t2Thresh || pca.dmodx[i] > dThresh;
        return (
          <g key={i}>
            <circle cx={toX(t)} cy={toY(pca.dmodx[i])} r={outlier ? 5.5 : 4}
              fill={outlier ? "#E63946" : "#457B9D"} fillOpacity="0.7" stroke="#fff" strokeWidth="1">
              <title>{`${pca.obsNames[i]}: T²=${t.toFixed(2)}, DModX=${pca.dmodx[i].toFixed(2)}`}</title>
            </circle>
            {outlier && <text x={toX(t)+6} y={toY(pca.dmodx[i])-5} fill="#E63946" fontSize="8" fontWeight="600">{pca.obsNames[i]}</text>}
          </g>
        );
      })}
      <text x={m.l+w/2} y={height-8} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600">T² Hotelling</text>
      <text x={14} y={m.t+h/2} textAnchor="middle" fill="#475569" fontSize="10" fontWeight="600" transform={`rotate(-90,14,${m.t+h/2})`}>DModX</text>
      <text x={m.l} y={m.t-8} fill="#334155" fontSize="11" fontWeight="700">Diagnostic — T² vs DModX</text>
    </svg>
  );
}

// ─── Data Table ──────────────────────────────────────────────────
function DataTable({ headers, rows, maxRows = 30, highlight }) {
  return (
    <div className="overflow-auto max-h-64 rounded-lg border border-slate-200">
      <table className="w-full text-xs">
        <thead className="sticky top-0">
          <tr className="bg-slate-700 text-white">
            {headers.map((h, i) => <th key={i} className="px-3 py-2 text-left font-semibold whitespace-nowrap">{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, maxRows).map((row, i) => (
            <tr key={i} className={`${i%2===0 ? 'bg-white' : 'bg-slate-50'} hover:bg-blue-50 transition-colors`}>
              {row.map((cell, j) => (
                <td key={j} className={`px-3 py-1.5 whitespace-nowrap ${highlight && highlight(i,j) ? 'font-bold text-red-600' : 'text-slate-600'}`}>
                  {typeof cell === 'number' ? cell.toFixed(4) : cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ─── Main App ────────────────────────────────────────────────────
const TABS = [
  { id: "scree", label: "Éboulis", icon: "📊" },
  { id: "scores", label: "Scores", icon: "⚬" },
  { id: "loadings", label: "Loadings", icon: "🎯" },
  { id: "biplot", label: "Biplot", icon: "◈" },
  { id: "contrib", label: "Contributions", icon: "▥" },
  { id: "cos2", label: "Cos²", icon: "◧" },
  { id: "diag", label: "Diagnostic", icon: "⚠" },
  { id: "tables", label: "Tableaux", icon: "▤" },
];

export default function ACPApp() {
  const [rawData, setRawData] = useState(null);
  const [pca, setPca] = useState(null);
  const [groups, setGroups] = useState(null);
  const [tab, setTab] = useState("scree");
  const [pcX, setPcX] = useState(0);
  const [pcY, setPcY] = useState(1);
  const [scaling, setScaling] = useState("standardize");
  const [showLabels, setShowLabels] = useState(true);
  const [showEllipses, setShowEllipses] = useState(true);
  const [useCorr, setUseCorr] = useState(true);
  const [contribType, setContribType] = useState("obs");
  const [contribPC, setContribPC] = useState(0);
  const [tableView, setTableView] = useState("eigenvalues");
  const fileRef = useRef();
  const [fileName, setFileName] = useState("");
  const [error, setError] = useState("");
  
  const runPCA = useCallback((data, sc) => {
    try {
      const result = computePCA(data.matrix, data.varNames, data.obsNames, sc);
      setPca(result);
      setGroups(data.groups);
      setError("");
    } catch (e) {
      setError("Erreur de calcul: " + e.message);
    }
  }, []);
  
  const loadDemo = () => {
    const data = parseCSV(DEMO_DATA);
    setRawData(data);
    setFileName("Données démo (6 variables × 20 observations)");
    runPCA(data, scaling);
  };
  
  const handleFile = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = (ev) => {
      const data = parseCSV(ev.target.result);
      if (!data || data.matrix.length < 3 || data.varNames.length < 2) {
        setError("Le fichier doit contenir au moins 3 observations et 2 variables numériques.");
        return;
      }
      setRawData(data);
      runPCA(data, scaling);
    };
    reader.readAsText(file);
  };
  
  useEffect(() => {
    if (rawData) runPCA(rawData, scaling);
  }, [scaling, rawData, runPCA]);
  
  if (!pca) {
    return (
      <div className="min-h-screen flex items-center justify-center p-4" style={{background: 'linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%)'}}>
        <div className="max-w-lg w-full">
          <div className="text-center mb-8">
            <div className="inline-flex items-center justify-center w-20 h-20 rounded-2xl mb-4" style={{background: 'linear-gradient(135deg, #457B9D, #1D3557)'}}>
              <span className="text-3xl">◈</span>
            </div>
            <h1 className="text-3xl font-bold text-white mb-2" style={{fontFamily: "'Georgia', serif"}}>
              Analyse en Composantes Principales
            </h1>
            <p className="text-slate-400 text-sm">Exploration multivariée interactive</p>
          </div>
          
          <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 space-y-4">
            <div>
              <label className="block text-slate-300 text-sm font-medium mb-2">Importer vos données (CSV / TSV)</label>
              <input ref={fileRef} type="file" accept=".csv,.tsv,.txt" onChange={handleFile}
                className="block w-full text-sm text-slate-300 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-semibold file:bg-blue-600 file:text-white hover:file:bg-blue-500 file:cursor-pointer cursor-pointer" />
              <p className="text-slate-500 text-xs mt-2">Format: 1ère ligne = en-têtes. Colonne texte optionnelle = étiquettes/groupes. Séparateur auto-détecté (virgule, point-virgule, tabulation).</p>
            </div>
            
            <div className="flex items-center gap-3">
              <div className="flex-1 h-px bg-white/10"></div>
              <span className="text-slate-500 text-xs">ou</span>
              <div className="flex-1 h-px bg-white/10"></div>
            </div>
            
            <button onClick={loadDemo}
              className="w-full py-3 rounded-xl text-white font-semibold transition-all hover:scale-[1.02] active:scale-[0.98]"
              style={{background: 'linear-gradient(135deg, #457B9D, #1D3557)'}}>
              Charger le jeu de données démo
            </button>
            
            {error && <p className="text-red-400 text-sm bg-red-400/10 rounded-lg p-3">{error}</p>}
          </div>
          
          <p className="text-center text-slate-600 text-xs mt-6">Inspiré de SIMCA-P® & XLSTAT® — Calculs 100% navigateur</p>
        </div>
      </div>
    );
  }
  
  const nComp = pca.nComp;
  const pcOptions = Array.from({length: nComp}, (_, i) => i);
  
  return (
    <div className="min-h-screen" style={{background: '#f1f5f9'}}>
      {/* Header */}
      <div className="sticky top-0 z-30 border-b border-slate-200 px-4 py-2 flex items-center gap-3" style={{background: 'linear-gradient(135deg, #1D3557, #457B9D)'}}>
        <span className="text-xl">◈</span>
        <div className="flex-1 min-w-0">
          <h1 className="text-white font-bold text-sm truncate">ACP — {fileName}</h1>
          <p className="text-blue-200 text-xs">{pca.obsNames.length} obs × {pca.varNames.length} var</p>
        </div>
        <button onClick={() => { setPca(null); setRawData(null); setFileName(""); }}
          className="text-xs text-blue-200 hover:text-white border border-blue-300/30 rounded-lg px-3 py-1">
          Nouveau
        </button>
      </div>
      
      {/* Tabs */}
      <div className="sticky top-[52px] z-20 bg-white border-b border-slate-200 overflow-x-auto">
        <div className="flex">
          {TABS.map(t => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`flex items-center gap-1.5 px-4 py-2.5 text-xs font-medium whitespace-nowrap transition-all border-b-2 ${
                tab === t.id ? 'border-blue-600 text-blue-700 bg-blue-50/50' : 'border-transparent text-slate-500 hover:text-slate-700'
              }`}>
              <span>{t.icon}</span>{t.label}
            </button>
          ))}
        </div>
      </div>
      
      {/* Controls */}
      {["scores","loadings","biplot"].includes(tab) && (
        <div className="bg-white border-b border-slate-200 px-4 py-2 flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-1 text-slate-600">
            <span className="font-medium">X:</span>
            <select value={pcX} onChange={e => setPcX(+e.target.value)} className="border rounded px-2 py-1 bg-slate-50">
              {pcOptions.map(i => <option key={i} value={i}>PC{i+1}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1 text-slate-600">
            <span className="font-medium">Y:</span>
            <select value={pcY} onChange={e => setPcY(+e.target.value)} className="border rounded px-2 py-1 bg-slate-50">
              {pcOptions.map(i => <option key={i} value={i}>PC{i+1}</option>)}
            </select>
          </label>
          <label className="flex items-center gap-1 text-slate-600">
            <span className="font-medium">Centrage:</span>
            <select value={scaling} onChange={e => setScaling(e.target.value)} className="border rounded px-2 py-1 bg-slate-50">
              <option value="standardize">Centré-réduit</option>
              <option value="center">Centré</option>
            </select>
          </label>
          {tab === "scores" && (
            <>
              <label className="flex items-center gap-1.5 text-slate-600 cursor-pointer">
                <input type="checkbox" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} className="rounded" />
                Étiquettes
              </label>
              <label className="flex items-center gap-1.5 text-slate-600 cursor-pointer">
                <input type="checkbox" checked={showEllipses} onChange={e => setShowEllipses(e.target.checked)} className="rounded" />
                Ellipses 95%
              </label>
            </>
          )}
          {tab === "loadings" && (
            <label className="flex items-center gap-1.5 text-slate-600 cursor-pointer">
              <input type="checkbox" checked={useCorr} onChange={e => setUseCorr(e.target.checked)} className="rounded" />
              Cercle des corrélations
            </label>
          )}
        </div>
      )}
      
      {/* Content */}
      <div className="p-4 max-w-4xl mx-auto">
        {tab === "scree" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <ScreePlot eigenvalues={pca.eigenvalues} explainedVar={pca.explainedVar} cumVar={pca.cumVar} width={600} height={320} />
            <div className="mt-4">
              <DataTable
                headers={["Composante", "Valeur propre", "% Variance", "% Cumulé"]}
                rows={pca.eigenvalues.map((ev, i) => [`PC${i+1}`, ev, pca.explainedVar[i], pca.cumVar[i]])}
              />
            </div>
          </div>
        )}
        
        {tab === "scores" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <ScorePlot pca={pca} pcX={pcX} pcY={pcY} groups={groups} showLabels={showLabels} showEllipses={showEllipses} width={580} height={440} />
          </div>
        )}
        
        {tab === "loadings" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <LoadingPlot pca={pca} pcX={pcX} pcY={pcY} useCorr={useCorr} width={500} height={440} />
          </div>
        )}
        
        {tab === "biplot" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <BiPlot pca={pca} pcX={pcX} pcY={pcY} groups={groups} showLabels={showLabels} width={580} height={460} />
          </div>
        )}
        
        {tab === "contrib" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <div className="flex gap-3 mb-3 text-xs">
              <select value={contribType} onChange={e => setContribType(e.target.value)} className="border rounded px-2 py-1 bg-slate-50">
                <option value="obs">Observations</option>
                <option value="var">Variables</option>
              </select>
              <select value={contribPC} onChange={e => setContribPC(+e.target.value)} className="border rounded px-2 py-1 bg-slate-50">
                {pcOptions.map(i => <option key={i} value={i}>PC{i+1}</option>)}
              </select>
            </div>
            <ContribBar pca={pca} pc={contribPC} type={contribType} width={580} height={300} />
          </div>
        )}
        
        {tab === "cos2" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <Cos2Heatmap pca={pca} width={550} height={300} />
          </div>
        )}
        
        {tab === "diag" && (
          <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
            <DiagnosticPlot pca={pca} width={560} height={340} />
            <p className="text-xs text-slate-500 mt-2">Points rouges = outliers potentiels (T² élevé et/ou DModX élevé). Seuils indicatifs.</p>
          </div>
        )}
        
        {tab === "tables" && (
          <div className="space-y-4">
            <div className="flex gap-2 text-xs flex-wrap">
              {[
                ["eigenvalues", "Valeurs propres"],
                ["scores", "Scores"],
                ["loadings", "Loadings"],
                ["contrib", "Contributions"],
                ["cos2obs", "Cos² observations"],
              ].map(([id, label]) => (
                <button key={id} onClick={() => setTableView(id)}
                  className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                    tableView === id ? 'bg-slate-700 text-white' : 'bg-white text-slate-600 border border-slate-200 hover:bg-slate-50'
                  }`}>{label}</button>
              ))}
            </div>
            <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-4">
              {tableView === "eigenvalues" && (
                <DataTable
                  headers={["Comp.", "λ", "% Var.", "% Cum."]}
                  rows={pca.eigenvalues.map((ev, i) => [`PC${i+1}`, ev, pca.explainedVar[i], pca.cumVar[i]])}
                />
              )}
              {tableView === "scores" && (
                <DataTable
                  headers={["Obs.", ...pca.eigenvalues.map((_, i) => `PC${i+1}`)]}
                  rows={pca.scores.map((s, i) => [pca.obsNames[i], ...s])}
                />
              )}
              {tableView === "loadings" && (
                <DataTable
                  headers={["Variable", ...pca.eigenvalues.map((_, i) => `PC${i+1}`)]}
                  rows={pca.varNames.map((v, vi) => [v, ...pca.loadings.map(l => l[vi])])}
                />
              )}
              {tableView === "contrib" && (
                <DataTable
                  headers={["Obs.", ...pca.eigenvalues.map((_, i) => `PC${i+1}`)]}
                  rows={pca.contributions.map((c, i) => [pca.obsNames[i], ...c])}
                  highlight={(i, j) => j > 0 && pca.contributions[i][j-1] > 100/pca.obsNames.length}
                />
              )}
              {tableView === "cos2obs" && (
                <DataTable
                  headers={["Obs.", ...pca.eigenvalues.map((_, i) => `PC${i+1}`)]}
                  rows={pca.cos2.map((c, i) => [pca.obsNames[i], ...c])}
                  highlight={(i, j) => j > 0 && pca.cos2[i][j-1] > 0.5}
                />
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
