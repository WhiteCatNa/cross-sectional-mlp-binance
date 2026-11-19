"""Fixed-weight composition regressions: no fitting and no missing-data reweighting."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fixed_signal_combinations import COMBINATIONS,PRIMARY,combination_scores


def inputs():
    index=pd.date_range('2023-01-01',periods=4,freq='1D')
    a=pd.DataFrame(np.tile(np.linspace(-1,1,10),(4,1)),index=index)
    return {'fund_28d':a,'nr_28d':a.iloc[:,::-1].set_axis(a.columns,axis=1),'max_28':a*.5}


def test_signed_directions_and_equal_weights():
    f=inputs()
    pd.testing.assert_frame_equal(combination_scores(f,'funding_28d'),-f['fund_28d'])
    pd.testing.assert_frame_equal(combination_scores(f,'momentum_28d'),f['nr_28d'])
    pd.testing.assert_frame_equal(combination_scores(f,PRIMARY),(-f['fund_28d']+f['nr_28d'])/2)
    np.testing.assert_allclose(combination_scores(f,'top3_equal'),
        (-f['fund_28d']+f['nr_28d']+f['max_28'])/3)


def test_missing_component_never_redistributes_weight():
    f=inputs();f['fund_28d'].iloc[1,3]=np.nan
    assert np.isnan(combination_scores(f,PRIMARY).iloc[1,3])
    assert np.isnan(combination_scores(f,'top3_equal').iloc[1,3])
    assert np.isfinite(combination_scores(f,'momentum_28d').iloc[1,3])


def test_future_observations_do_not_change_earlier_combinations():
    f=inputs();before={name:combination_scores(f,name) for name in COMBINATIONS}
    for frame in f.values():frame.iloc[2:]=999
    for name in COMBINATIONS:
        pd.testing.assert_frame_equal(before[name].iloc[:2],combination_scores(f,name).iloc[:2])


def test_mismatched_axes_rejected():
    f=inputs();f['nr_28d']=f['nr_28d'].iloc[:-1]
    with pytest.raises(ValueError,match='axes must match'):combination_scores(f,PRIMARY)


def test_presets_are_immutable_and_absolute_weights_sum_to_one():
    with pytest.raises(TypeError):COMBINATIONS[PRIMARY]['fund_28d']=-.9
    with pytest.raises(TypeError):COMBINATIONS['new']={}
    assert all(sum(map(abs,w.values()))==pytest.approx(1.) for w in COMBINATIONS.values())
