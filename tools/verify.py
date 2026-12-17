import csv
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pygame as pg
from baseline import fit_baseline
from data import load, Normalizer
from experiments import CONFIGS, evaluate
from gui import App, Round
from scratch import KNN


def check_core():
    tiny = np.array([[6,7],[8,6],[6,3],[2,3],[12,14],[11,18]])
    classes = np.array([0,1,1,1,0,0])
    for k, pred in [(1,0),(3,1),(5,1)]:
        result,votes,indices,distances = KNN(k).fit(tiny,classes).explain([6,6])
        assert result==pred and np.array_equal(distances,[1,2,3,5,10][:k])
    assert KNN(2).fit(np.array([[-1],[1]]),[2,0]).predict([[0]])[0]==0
    assert KNN(1).fit([[-1],[1]],[2,0]).predict([[0]])[0]==2
    assert KNN(1,'manhattan').fit([[3,4]],[0]).neighbors([[0,0]])[1][0,0]==7
    for name, total, train in [('Iris',150,105),('Wine',178,124)]:
        ds=load(name); rows,labels,lo,hi,class_counts=ds.overview()
        assert len(rows)==total and len(ds.train)==train and class_counts.sum()==total
        ng=Normalizer.fit(ds.train)
        assert np.allclose(ng.transform(ds.train).mean(axis=0),0)
        for mystery in ds.train:
            game=Round(ds.train)
            for _ in range(24):
                f,q,split=game.question(); prev=len(game.remaining)
                if split:
                    sub=ds.train[game.remaining]
                    scores=[]
                    for col in sub.T:
                        _,counts=np.unique(col,return_counts=True)
                        scores.extend(abs(2*np.cumsum(counts)[:-1]-prev))
                    imbalance=abs(np.count_nonzero(sub[:,f]>q)*2-prev)
                    assert imbalance==min(scores)
                game.answer(bool(mystery[f]>q))
                assert len(game.remaining)<=prev and len(game.remaining)>0
                assert np.all(game.low<=mystery) and np.all(mystery<=game.high)
            assert game.step==24 and not game.question()[2]
        _, scores=evaluate(name,5)
        assert len(scores)==6
        for key,(curve,matrix) in scores.items():
            assert curve[0][0]==1 and curve[-1][0]==train
            assert matrix.sum()==len(ds.test)
            assert np.isclose(matrix.trace()/matrix.sum(),next(r[2] for r in curve if r[0]==5))
        print(f'{name}: core, confusion matrices and all {train} training-row game paths pass',flush=True)


def click(app,x,y):
    pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN,{'pos':(x,y),'button':1}))


def record(folder):
    folder.mkdir(parents=True,exist_ok=True)
    app=App(); app.window=pg.display.set_mode((1440,900))
    app.paint(); pg.image.save(app.window,str(folder/'01-menu.png'))
    app.select_mode('ask'); app.start_selected(); assert app.screen=='data'
    app.paint(); pg.image.save(app.window,str(folder/'02-data-iris.png'))
    app.go('menu');app.choose_dataset('Wine');app.start_selected();app.paint()
    pg.image.save(app.window,str(folder/'03-data-wine.png'))
    click(app,412,768)
    for event in pg.event.get(): app.event(event)
    assert app.screen=='game' and app.round_mode=='ask'
    app.paint();click(app,746,316)
    for event in pg.event.get(): app.event(event)
    assert app.manual_feature==1
    app.paint();click(app,668,408)
    for event in pg.event.get(): app.event(event)
    assert app.manual_step==5
    app.paint();click(app,1225,543)
    for event in pg.event.get(): app.event(event)
    assert app.game.step==1
    app.tick(1);app.paint();pg.image.save(app.window,str(folder/'04-ask-yourself.png'))
    click(app,723,778)
    for event in pg.event.get(): app.event(event)
    assert app.screen=='reveal' and app.origin=='estimate'
    app.go('entry'); app.submit(); assert app.error
    app.example();app.paint();pg.image.save(app.window,str(folder/'05-direct-entry.png'))
    app.submit();assert app.screen=='reveal' and app.origin=='exact'
    app.go('lab');app.paint();pg.image.save(app.window,str(folder/'08-wine-lab.png'))
    app.choose_dataset('Iris');app.select_mode('game');app.go('menu');app.paint()
    movie=folder/'KNN-full-round.mp4'
    command=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-video_size','1440x900','-framerate','60','-i','-', '-an',
             '-vf','scale=1152:720','-c:v','libx264','-preset','ultrafast','-crf','23',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    mystery=app.ds.test[0]; timings=[]; saved=set()
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for frame in range(1570):
            if frame==77:
                click(app,1177,736)
            if 140<=frame<140+24*49 and (frame-140)%49==0:
                feat,value,_=app.game.question()
                click(app,1225 if mystery[feat]>value else 968,543)
            if frame==1487:
                click(app,364,40)
            now=perf_counter()
            for event in pg.event.get():app.event(event)
            app.tick(1/60);app.paint()
            if app.screen=='game':timings.append(perf_counter()-now)
            if app.screen=='game' and app.game.step==2 and 'game' not in saved and frame%49==28:
                pg.image.save(app.window,str(folder/'06-game.png'));saved.add('game')
            if app.screen=='game' and app.game.step==11 and 'phase2' not in saved:
                pg.image.save(app.window,str(folder/'07-refinement.png'));saved.add('phase2')
            if app.screen=='reveal' and app.age>1 and 'reveal' not in saved:
                pg.image.save(app.window,str(folder/'09-reveal.png'));saved.add('reveal')
            if app.screen=='lab' and 'lab' not in saved:
                pg.image.save(app.window,str(folder/'10-iris-lab.png'));saved.add('lab')
            enc.stdin.write(pg.image.tobytes(app.window,'RGB'))
        enc.stdin.close()
        if enc.wait()!=0:raise RuntimeError('Video encode failed.')
    assert app.game.step==24 and saved=={'game','phase2','reveal','lab'}
    print(f'Full round recorded; game update + draw p95 {np.percentile(timings,95)*1000:.1f} ms; max {max(timings)*1000:.1f} ms',flush=True)
    pg.quit()


if __name__=='__main__':
    check_core()
    if len(sys.argv)>1: record(Path(sys.argv[1]))
