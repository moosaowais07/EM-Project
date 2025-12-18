import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button


N = 170
L = 2.0
x = np.linspace(-L, L, N)
y = np.linspace(-L, L, N)
dx = x[1] - x[0]
dy = y[1] - y[0]
X, Y = np.meshgrid(x, y, indexing="xy")

dt = 0.015


dye = np.zeros((N, N), dtype=float)

def add_dye(x0, y0, r=0.12, amount=2.5):
    global dye
    dye += amount * np.exp(-((X-x0)**2 + (Y-y0)**2)/(2*r*r))

add_dye(0.0, 0.7)


def velocity_field(alpha, omega, press):
    # curl / rotation part
    u = -omega * Y
    v =  omega * X

    # divergence (source/sink) part
    u += alpha * X
    v += alpha * Y

    # pressure bump: force ~ -∇p 
    if press != 0:
        p = np.exp(-(X**2 + Y**2))
        dpdy, dpdx = np.gradient(p, dy, dx)  #(∂p/∂y, ∂p/∂x)
        u += -press * dpdx
        v += -press * dpdy

    return u, v


def bilinear_sample(F, Xq, Yq):
    gx = (Xq + L) / (2*L) * (N - 1)
    gy = (Yq + L) / (2*L) * (N - 1)

    gx = np.clip(gx, 0, N-1)
    gy = np.clip(gy, 0, N-1)

    x0 = np.floor(gx).astype(int)
    y0 = np.floor(gy).astype(int)
    x1 = np.clip(x0 + 1, 0, N-1)
    y1 = np.clip(y0 + 1, 0, N-1)

    sx = gx - x0
    sy = gy - y0

    f00 = F[y0, x0]
    f10 = F[y0, x1]
    f01 = F[y1, x0]
    f11 = F[y1, x1]

    return (1-sx)*(1-sy)*f00 + sx*(1-sy)*f10 + (1-sx)*sy*f01 + sx*sy*f11

def advect(F, u, v):
    Xb = np.clip(X - u*dt, -L, L)
    Yb = np.clip(Y - v*dt, -L, L)
    return bilinear_sample(F, Xb, Yb)


gate_x = 0.7
gate_half = 0.6
gate_i = np.argmin(np.abs(x - gate_x))

def compute_flux(u):
    mask = (y >= -gate_half) & (y <= gate_half)
    return np.sum(u[mask, gate_i]) * dy


fig, ax = plt.subplots(figsize=(7.5, 7.5))
plt.subplots_adjust(bottom=0.30)

ax.set_title("Virtual Water Tank")
ax.set_aspect("equal")
ax.set_xlim(-L, L)
ax.set_ylim(-L, L)


im = ax.imshow(
    dye, extent=[-L, L, -L, L], origin="lower",
    cmap="Blues", vmin=0, vmax=0.6, interpolation="bilinear"
)

ax.plot([gate_x, gate_x], [-gate_half, gate_half], color="black", lw=3)

flux_text = ax.text(-1.95, 1.75, "", fontsize=10)


probe_step = 12
Xp = X[::probe_step, ::probe_step]
Yp = Y[::probe_step, ::probe_step]


u_cur, v_cur = velocity_field(0.0, 1.0, 0.0)

quiver = ax.quiver(
    Xp, Yp,
    u_cur[::probe_step, ::probe_step],
    v_cur[::probe_step, ::probe_step],
    color="black",
    alpha=0.35,
    scale=22,
    width=0.003
)


ax_alpha = plt.axes([0.2, 0.20, 0.6, 0.03])
ax_omega = plt.axes([0.2, 0.15, 0.6, 0.03])
ax_press = plt.axes([0.2, 0.10, 0.6, 0.03])

s_alpha = Slider(ax_alpha, "Source/Sink (div)", -1.0, 1.0, valinit=0.0)
s_omega = Slider(ax_omega, "Rotation (curl)", 0.0, 2.0, valinit=1.0)
s_press = Slider(ax_press, "Pressure bump", 0.0, 2.0, valinit=0.0)


ax_reset = plt.axes([0.38, 0.02, 0.20, 0.06])
btn_reset = Button(ax_reset, "Reset dye")

ax_reset_all = plt.axes([0.02, 0.02, 0.28, 0.06])   # left, bottom, width, height
btn_reset_all = Button(ax_reset_all, "Reset ALL (defaults)")

def reset_all(event):
    global dye

    s_alpha.reset()
    s_omega.reset()
    s_press.reset()

    dye[:] = 0.0
    add_dye(0.0, 0.7)

    update_velocity_from_sliders()
    im.set_data(dye)
    fig.canvas.draw_idle()

btn_reset_all.on_clicked(reset_all)


def reset(event):
    global dye
    dye[:] = 0.0
    add_dye(0.0, 0.7)
    im.set_data(dye)
    fig.canvas.draw_idle()

btn_reset.on_clicked(reset)

ax_drop = plt.axes([0.60, 0.02, 0.24, 0.06])
btn_drop = Button(ax_drop, "Add dye")

def drop(event):
    add_dye(np.random.uniform(-0.7, 0.7), np.random.uniform(-0.7, 0.7), r=0.10, amount=2.0)
    fig.canvas.draw_idle()

btn_drop.on_clicked(drop)


def update_velocity_from_sliders(val=None):
    global u_cur, v_cur
    u_cur, v_cur = velocity_field(s_alpha.val, s_omega.val, s_press.val)

   
    quiver.set_UVC(
        u_cur[::probe_step, ::probe_step],
        v_cur[::probe_step, ::probe_step]
    )

    
    flux_text.set_text(f"Flux through gate: {compute_flux(u_cur):.3f}")

    fig.canvas.draw_idle()

s_alpha.on_changed(update_velocity_from_sliders)
s_omega.on_changed(update_velocity_from_sliders)
s_press.on_changed(update_velocity_from_sliders)

update_velocity_from_sliders()


def anim_update(frame):
    global dye
    dye = advect(dye, u_cur, v_cur)
    im.set_data(dye)
    return (im,)

ani = FuncAnimation(fig, anim_update, interval=30, blit=False)
plt.show()
