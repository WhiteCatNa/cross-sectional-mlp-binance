"""FastAPI backend for the RSI Institutional Live Trading Terminal (Gen 10 / Gen 12)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from roles.rsi_20261115.live_system import DEFAULT_STATE_DIR, LIVE_SYS_DIR
from roles.rsi_20261115.live_system.live_runner import AccountBusyError, LiveSystemController
from roles.rsi_20261115.live_system.strategy_engine import PRESETS


class ActivateReq(BaseModel):
    preset: str = Field(default='gen10_cont_conv')
    mode: str = Field(default='paper')
    capital: float = Field(default=20000.0, gt=0)
    target_vol: float = Field(default=0.05, ge=0.02, le=0.12)
    leverage: int = Field(default=3, ge=1, le=5)
    kill_drawdown: float = Field(default=0.08, ge=0.03, le=0.25)
    confirm: str = Field(default='')


class RunReq(BaseModel):
    dry_run: bool = False


class FlattenReq(BaseModel):
    destination: str = Field(default='off')
    reason: str = Field(default='ui_manual_flatten')


def create_app(state_dir: Path = DEFAULT_STATE_DIR,
               controller: Optional[LiveSystemController] = None) -> FastAPI:
    app = FastAPI(title='RSI Institutional Live Trading Terminal', version='1.0.0')
    ctrl = controller or LiveSystemController(state_dir=state_dir)
    static_index = LIVE_SYS_DIR / 'static' / 'index.html'

    @app.get('/', response_class=HTMLResponse)
    def index():
        if not static_index.is_file():
            raise HTTPException(status_code=500, detail='Dashboard UI index.html missing')
        return FileResponse(static_index)

    @app.get('/api/overview')
    def overview(preset: Optional[str] = Query(default=None),
                 target_vol: Optional[float] = Query(default=None)):
        st = ctrl.load_state()
        p_id = preset if preset in PRESETS else st['preset']
        tvol = float(target_vol) if target_vol is not None else float(st['target_vol'])
        try:
            tel = ctrl.engine.compute_preset_telemetry(p_id, target_vol=tvol)
            pf = ctrl.preflight_audit(preset_id=p_id, mode=st['mode'], capital=float(st['capital']), target_vol=tvol)
            plan = ctrl.preview_plan(preset_override=p_id, target_vol_override=tvol)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        return {
            'state': st,
            'presets': ctrl.engine.list_presets(),
            'active_view_preset': p_id,
            'active_view_target_vol': tvol,
            'telemetry': tel,
            'preflight': pf,
            'plan': plan,
            'ledger': ctrl.read_ledger(limit=40),
            'logs': ctrl.read_logs(limit=60),
        }

    @app.get('/api/preflight')
    def preflight(preset: str = 'gen10_cont_conv', mode: str = 'paper',
                  capital: float = 20000.0, target_vol: float = 0.05):
        if preset not in PRESETS:
            raise HTTPException(status_code=400, detail=f'Unknown preset: {preset}')
        return ctrl.preflight_audit(preset_id=preset, mode=mode, capital=capital, target_vol=target_vol)

    @app.post('/api/control/activate')
    def control_activate(req: ActivateReq):
        try:
            st = ctrl.activate(
                preset=req.preset, mode=req.mode, capital=req.capital,
                target_vol=req.target_vol, leverage=req.leverage,
                kill_drawdown=req.kill_drawdown, confirm=req.confirm,
            )
            return {'ok': True, 'state': st}
        except (ValueError, PermissionError, RuntimeError, AccountBusyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post('/api/control/run')
    def control_run(req: RunReq):
        try:
            return {'ok': True, **ctrl.run_rebalance(dry_run_override=req.dry_run)}
        except (ValueError, RuntimeError, AccountBusyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post('/api/control/risk-check')
    def control_risk_check():
        try:
            return {'ok': True, **ctrl.check_intraday_risk()}
        except (RuntimeError, AccountBusyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post('/api/control/flatten')
    def control_flatten(req: FlattenReq):
        dest = 'killed' if req.destination == 'killed' else 'off'
        try:
            return {'ok': True, **ctrl.emergency_flatten(destination=dest, reason=req.reason)}
        except (RuntimeError, AccountBusyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post('/api/control/reset-kill-switch')
    def control_reset():
        try:
            return {'ok': True, 'state': ctrl.reset_kill_switch()}
        except (RuntimeError, AccountBusyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


app = create_app()
