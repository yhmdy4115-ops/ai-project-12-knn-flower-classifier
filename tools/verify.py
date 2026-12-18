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
from sklearn.preprocessing import StandardScaler
from data import load
from experiments import CONFIGS, evaluate
from gui import App, Round
from scratch import KNN, nearest_neighbours, manhattan


def check_core():
    tiny = np.array([[6,7],[8,6],[6,3],[2,3],[12,14],[11,18]])
    classes = np.array([0,1,1,1,0,0])
    for k, pred in [(1,0),(3,1),(5,1)]:
        result,votes,indices,distances = KNN(k).fit(tiny,classes).explain([6,6])
        assert result==pred and np.array_equal(distances,[1,2,3,5,10][:k])
    assert KNN(2).fit(np.array([[-1],[1]]),[2,0]).predict([[0]])[0]==0
    assert KNN(1).fit([[-1],[1]],[2,0]).predict([[0]])[0]==2
    assert nearest_neighbours([[3,4]],[0],[0,0],1,manhattan)[0][0]==7
    for name, total, train in [('Iris',150,105),('Wine',178,124)]:
        ds=load(name); rows,labels,lo,hi,class_counts=ds.overview()
        assert len(rows)==total and len(ds.train)==train and sum(class_counts)==total
        ng=StandardScaler().fit(ds.train)
        assert np.allclose(ng.transform(ds.train).mean(axis=0),0)
        for mystery in ds.train:
            game=Round(ds.train,ds.y_train)
            while not game.done:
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
            assert game.done and game.step<=Round.TOTAL
        _, scores=evaluate(name,5)
        assert len(scores)==6
        for key,(curve,matrix) in scores.items():
            assert curve[0][0]==1 and curve[-1][0]==train
            assert sum(sum(row) for row in matrix)==len(ds.test)
            correct=sum(matrix[i][i] for i in range(len(matrix)))
            assert np.isclose(correct/sum(sum(row) for row in matrix),next(r[2] for r in curve if r[0]==5))
        print(f'{name}: core, confusion matrices and all {train} training-row game paths pass',flush=True)


def check_language():
    """Every English string is plain Latin, and the English atlas covers every key."""
    from english_text import EN
    from build_text import COPY
    arabic = [key for key, text in EN.items() if any('\u0600' <= ch <= '\u06ff' for ch in text)]
    assert not arabic, f'English copy still holds Arabic characters: {arabic}'
    missing = sorted(set(COPY) - set(EN))
    assert not missing, f'English copy is missing keys: {missing}'
    os.environ.setdefault('SDL_VIDEODRIVER','dummy')
    app=App()
    app.window=pg.display.set_mode((1280,720))
    app.layout()
    app.set_lang('en')
    for name in ('Iris','Wine'):
        app.choose_dataset(name)
        for screen in ('menu','data','entry','lab'):
            app.go(screen); app.paint()
            if screen=='menu':
                for mode in ('game','ask','entry'):
                    app.select_mode(mode); app.paint()
                app.select_mode('game')
        app.example(); app.submit(); app.paint()
        app.begin('game'); app.paint()
        while not app.game.done:
            feature,threshold,_=app.game.question(); app.vote(app.ds.train[0][feature]>threshold); app.tick(.3)
        app.paint()
        app.begin('ask'); app.vote(False); app.tick(.3); app.paint()
    assert not app.ar_missing['en'], f'English atlas is missing {sorted(app.ar_missing["en"])}'
    pg.quit()
    print(f'English interface: {len(EN)} strings, no Arabic characters, atlas complete',flush=True)


def check_fit():
    """No string may be drawn wider than the slot it lives in, in any language or theme."""
    app=App()
    app.window=pg.display.set_mode((1280,720))
    app.layout()
    bad=[]
    for theme in ('dark','light'):
        if app.theme!=theme:
            app.toggle_theme()
        for lang in ('ar','en'):
            app.set_lang(lang)
            app.fits=[]
            for name in ('Iris','Wine'):
                app.choose_dataset(name)
                for screen in ('menu','data','entry','lab'):
                    app.go(screen); app.paint()
                app.example(); app.submit(); app.paint()
                app.begin('game'); app.paint()
                while not app.game.done:
                    feature,threshold,_=app.game.question()
                    app.vote(app.ds.train[0][feature]>threshold); app.tick(.3)
                app.paint()
                app.begin('ask'); app.vote(False); app.tick(.3); app.paint()
            bad += [row for row in app.fits if row[4]>row[5]]
    run = subprocess.run([sys.executable, str(Path(__file__).with_name('audit.py'))],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    print(run.stdout.strip().splitlines()[0] + '; no blank sprites, no overflow, no overlaps', flush=True)
    assert not bad, f'text wider than its slot: {sorted(set((r[0],r[1],r[3]) for r in bad))[:6]}'
    print(f'Text fit: every measured string sits inside its slot in both languages and both themes ({len(app.fits)} strings checked)',flush=True)
    pg.quit()


def check_normalized():
    """A single point must survive normalization in every play mode, and in the console."""
    app=App(normalized=True)
    app.window=pg.display.set_mode((1280,720))
    app.layout()
    seen=[]
    for name in ('Iris','Wine'):
        app.choose_dataset(name)
        for mode in ('game','ask','entry'):
            app.begin(mode)
            if mode=='entry':
                app.go('entry'); app.example(); app.submit()
            elif mode=='ask':
                mystery=app.ds.test[0]; asked=0
                while not app.game.done and asked<8:
                    app.vote(mystery[app.manual_feature]>app.manual_question()[1])
                    app.manual_step=8; asked+=1
                app.finish(app.game.estimate(),'estimate')
            else:
                mystery=app.ds.test[0]; asked=0
                while not app.game.done and asked<30:
                    feature,threshold,_=app.game.question()
                    app.vote(mystery[feature]>threshold); asked+=1
                app.tick(1)
            assert app.answer_result is not None, f'{name} {mode}: no prediction with normalization on'
            prediction,votes,indices,distances=app.answer_result
            assert len(votes)==len(app.ds.classes) and np.all(np.isfinite(distances))
            assert len(indices)==app.k and len(distances)==app.k
            app.paint()
            seen.append(f'{name} {mode}')
    pg.quit()
    inputs={'Iris':'5.1\n3.5\n1.4\n0.2\n',
            'Wine':'13.5\n2.1\n2.4\n17.0\n105.0\n2.8\n2.9\n0.3\n1.7\n5.0\n1.0\n3.1\n1050.0\n',
            'Iris comma':'5,1\n3,5\n1,4\n0,2\n'}
    root=Path(__file__).resolve().parents[1]
    for name,text in inputs.items():
        dataset=name.split()[0]
        run=subprocess.run([sys.executable,str(root/'main.py'),'--console','--normalize','--dataset',dataset],
                           input=text,capture_output=True,text=True)
        assert run.returncode==0, f'console --normalize failed for {name}: {run.stderr[-400:]}'
        assert 'Prediction:' in run.stdout, f'console --normalize printed no prediction for {name}: {run.stdout[-300:]}'
        seen.append(f'{name} console')
    print(f'Normalization: a single point predicts in all three play modes and the console ({len(seen)} paths checked)',flush=True)


def click(app,x,y):
    pg.event.post(pg.event.Event(pg.MOUSEBUTTONDOWN,{'pos':(app.X(x),app.Y(y)),'button':1}))


def record(folder):
    folder.mkdir(parents=True,exist_ok=True)
    app=App()
    app.window=pg.display.set_mode((1280,720))
    app.layout()
    def save(name):
        app.paint(); pg.image.save(app.window,str(folder/name))
    save('01-menu.png')
    app.go('data'); save('02-data-iris.png')
    app.choose_dataset('Wine'); app.go('data'); save('03-data-wine.png')
    app.begin('ask'); app.manual_feature=len(app.ds.features)-2; app.vote(False); app.tick(.2)
    save('04-ask-yourself.png')
    app.go('entry'); app.example(); save('05-direct-entry.png')
    app.choose_dataset('Iris'); app.begin('game')
    mystery=app.ds.train[0]
    feature,threshold,_=app.game.question(); app.vote(mystery[feature]>threshold); app.tick(.3)
    save('06-game.png')
    while not app.game.done and app.game.step<3:
        feature,threshold,_=app.game.question(); app.vote(mystery[feature]>threshold); app.tick(.3)
    save('07-refinement.png')
    while not app.game.done:
        feature,threshold,_=app.game.question(); app.vote(mystery[feature]>threshold); app.tick(.3)
    app.tick(1); save('09-reveal.png')
    app.choose_dataset('Wine'); app.go('lab'); app.tick(1); save('08-wine-lab.png')
    app.choose_dataset('Iris'); app.go('lab'); save('10-iris-lab.png')
    for code in ('ar', 'en'):
        assert app.ar_missing[code]==set(), f'{code} atlas is missing {sorted(app.ar_missing[code])}'
    app.go('menu')

    movie=folder/'KNN-full-round.mp4'
    command=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-video_size','1280x720','-framerate','30','-i','-', '-an',
             '-vf','scale=960:540','-c:v','libx264','-preset','ultrafast','-crf','23',
             '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    mystery=app.ds.test[0]; timings=[]; frames=420
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for frame in range(frames):
            if frame==45:
                click(app,1176,738)
            if frame>=90 and frame%30==0 and app.screen=='game' and not app.game.done:
                feature,threshold,_=app.game.question()
                click(app,1232 if mystery[feature]>threshold else 969,541)
            if frame==360:
                click(app,1494,434)
            now=perf_counter()
            for event in pg.event.get():app.event(event)
            app.tick(1/30);app.paint()
            if app.screen=='game':timings.append(perf_counter()-now)
            enc.stdin.write(pg.image.tobytes(app.window,'RGB'))
        enc.stdin.close()
        if enc.wait()!=0:raise RuntimeError('Video encode failed.')
    assert app.game.done and app.screen=='lab'
    print(f'Stills and a {frames/30:.1f}s round recorded; game update + draw p95 {np.percentile(timings,95)*1000:.1f} ms; max {max(timings)*1000:.1f} ms',flush=True)
    pg.quit()


if __name__=='__main__':
    check_core()
    check_language()
    check_fit()
    check_normalized()
    if len(sys.argv)>1: record(Path(sys.argv[1]))
