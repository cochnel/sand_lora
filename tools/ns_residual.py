"""Résidu de Navier-Stokes stationnaire incompressible d'un vent, sur la grille sigma de la scène :
r(p) = (u.grad)u + grad p - nu lap u  (pression p choisie pour minimiser |r|), et continuité div u.
Ecrit avec les briques de la grille : advection_grad, gradient de l'énergie visqueuse, adjoint de la divergence.
nu = 0 (Navier-Stokes de l'air à grand Reynolds, viscosité moléculaire négligeable) ou nu turbulent du modèle."""
import sys, torch
sys.path.insert(0, "tools")
import nn_wind_A as A

def ns_residual(g, vel, nu=0.0, iters=3000):
    vw = A.P["volume_weight"]
    v = vel.detach().clone().requires_grad_(True)
    fl = g.fields(v)
    adv = g.advection_grad(vel.detach(), vw)                      # (u.grad)u, même format que le vent
    if nu > 0:
        visc = torch.autograd.grad(g.energy(*fl, nu, 0.0, vw), v, retain_graph=True)[0]   # - nu lap u
    else:
        visc = torch.zeros_like(adv)
    div = g.divergence(*fl)
    mask = (torch.autograd.grad((adv + visc).pow(2).sum() * 0 + div.sum(), v, retain_graph=True)[0] != 0) | (adv != 0)
    base = (adv + visc) * mask
    p = torch.zeros_like(div, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.05)
    for _ in range(iters):                                         # pression = moindres carrés : min |base + grad p|
        gp = torch.autograd.grad((p * g.divergence(*fl)).sum(), v, create_graph=True, retain_graph=True)[0]
        loss = (base - gp * mask).pow(2).sum()                      # grad p = - adjoint de div
        opt.zero_grad(); loss.backward(retain_graph=True); opt.step()
    with torch.no_grad():
        r = base.norm().item(); rp = loss.item() ** 0.5
        d = div.detach()
        return rp / max(r, 1e-12), d.pow(2).mean().sqrt().item(), d[:4].pow(2).mean().sqrt().item()
