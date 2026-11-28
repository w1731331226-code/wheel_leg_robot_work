"""Display the live MuJoCo camera from the current official PPO collection episode."""
import json
from pathlib import Path
import sys
import gi
gi.require_version('Gtk','3.0')
from gi.repository import Gtk, GLib, GdkPixbuf

run=Path(sys.argv[1])
window=Gtk.Window(title='MuJoCo · 官方场地 · 高层 PPO 正式训练')
window.set_default_size(820,690)
box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6)
window.add(box)
heading=Gtk.Label(label='正在启动正式训练')
view=Gtk.Image()
detail=Gtk.Label()
metrics=Gtk.Label()
for widget,expand in ((heading,False),(view,True),(detail,False),(metrics,False)):
    box.pack_start(widget,expand,expand,3)
last=None
phases={'collecting':'采集中','updating':'更新中','comparing':'批末对照','stopped':'已停止','complete':'已完成','error':'运行异常'}
routes={'fly_ramp_to_underpass_navigation':'飞坡 → 隧道','platform_to_highland_to_threshold_navigation':'平台 → 中央高地 → 低门槛',
        'fortress_to_highland23_navigation':'堡垒 → 23° 高地','undulating_road_navigation':'官方起伏路段','highland_low_threshold_navigation':'低门槛',
        'central_highland_to_threshold_navigation':'中央高地 → 低门槛','central_highland_to_underpass_navigation':'中央高地 → 隧道'}


def refresh():
    global last
    if not (run/'status.json').exists():
        return True
    status=json.loads((run/'status.json').read_text())
    phase=status['phase']
    if phase in ('collecting','updating') and not Path(f"/proc/{status['pid']}").exists():
        phase='error'
    target=status.get('goal_cad_xy')
    task=f'导航至 ({target[0]:.2f}, {target[1]:.2f}) m' if target else routes.get(status.get('task'),'')
    if status.get('evaluation'):
        window.set_title('MuJoCo · 官方场地 · 冻结策略物理评估')
        heading.set_text(f"冻结策略评估 {status.get('episode',0)} / {status['budget']} · {task} · {phases[phase]}")
    else:
        heading.set_text(f"第 {status.get('episode',0)} / {status['budget']} 回合 · {task} · {phases[phase]}")
    if phase=='comparing':
        heading.set_text(f"批末对照 · {task} · {status['comparison_arm']}")
    episode=run/status.get('active_path','')
    photo=episode/'live.jpg'
    if photo.is_file():
        stamp=(str(episode),photo.stat().st_mtime_ns)
        if stamp!=last:
            view.set_from_pixbuf(GdkPixbuf.Pixbuf.new_from_file(str(photo)))
            last=stamp
        detail.set_text((episode/'live_status.txt').read_text())
    else:
        view.clear()
        detail.set_text('正在准备回合与相机')
    text=(f"冻结权重 · 已通过 {status['successes']} / {status.get('episode',0)}" if status.get('evaluation') else
          f"正式更新 {status['updates']} 次 · 成功 {status['successes']} / {status['updates']}")
    recent=status.get('last_update')
    if recent:
        text+=f" · 上回合回报 {recent['return_discounted']:+.3f} · 物理耗时 {recent['physical_s']:.2f} s · KL {recent['approximate_kl']:.5f}"
    if 'task_acceptance_passes' in status:
        text+=f" · 任务通过记录 {status['task_acceptance_passes']} / {status['task_acceptance_total']}"
    metrics.set_text(text)
    return phase != 'complete'


window.connect('destroy',Gtk.main_quit)
window.show_all()
window.present()
GLib.timeout_add(160,refresh)
Gtk.main()
