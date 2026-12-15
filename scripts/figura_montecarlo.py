import numpy as np
rng=np.random.default_rng(0); S=0.068; h=36
def cloud(p):
    n=1000
    a=np.radians(p+rng.normal(0,1.5,n)); H=h+rng.normal(0,1.5,n); b=np.radians(rng.normal(0,3,n))
    D=H/np.tan(a); x=D*np.cos(b)+rng.normal(0,2,n); y=D*np.sin(b)+rng.normal(0,2,n)
    s=np.sqrt(np.linalg.eigvalsh(np.cov(x,y))[-1]); x0=h/np.tan(np.radians(p))
    print(p,x0,s,np.mean(np.hypot(x-x0,y)<s),np.mean(np.hypot(x-x0,y)<3*s),x.max())
    return x0,s,x[:300],y[:300]
L=r'''% =====================================================================
%  Figura: nube de posiciones de Monte Carlo (TikZ)
%  Se incluye desde el capitulo 4 con \input{figures/montecarlo}
%  A escala. UAS a 36 m, errores de la tabla de errores supuestos
%  (altura: 1,5 m). Calculo con 1.000 repeticiones; se dibujan 300.
% =====================================================================
\definecolor{azulhuella}{HTML}{0072B2}
\definecolor{naranjahuella}{HTML}{D55E00}
\begin{tikzpicture}[font=\footnotesize, >={Stealth[length=2mm]}]
  \draw[dotted, thick, black!50] (0,0) -- (13.6,0);
  \draw[fill=black] (0,0) circle (2.2pt) node[above=2pt] {UAS};
'''
for p,t,up in((36,'cerca',1.0),(15,'lejos',1.75)):
    x0,s,x,y=cloud(p)
    L+="  \\fill[azulhuella, opacity=0.45]\n"
    pts=[f"({a*S:.2f},{b*S:.2f}) circle (0.7pt)" for a,b in zip(x,y)]
    L+="\n".join("    "+" ".join(pts[i:i+4]) for i in range(0,len(pts),4))+";\n"
    L+=f"  \\draw[naranjahuella, very thick] ({x0*S:.3f},0) circle ({s*S:.3f});\n"
    L+=f"  \\fill[black] ({x0*S:.3f},0) circle (1.6pt);\n"
    m=f"{s:.0f}"
    L+=f"  \\node[align=center] at ({x0*S:.3f},{up}) {{\\textbf{{A {x0:.0f}~m del UAS}}\\\\{{\\color{{naranjahuella}}$\\sigma_{{\\mathrm{{geo}}}} \\approx {m}$~m}}}};\n"
L+=rf'''  \draw[|-|] (0,-1.35) -- node[below] {{20~m}} ({20*S:.3f},-1.35);
\end{{tikzpicture}}
'''
open('montecarlo.tex','w').write(L)
