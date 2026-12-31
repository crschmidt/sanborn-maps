"""Read story numbers by eye. Run after assemble.py.
python review.py sheets [min_area_m2]      numbered sheets of parts with no figure or a doubtful one, largest first -> work/eye/r*.jpg
python review.py answer r0 0=2 3=1.5B 7=-  save readings for sheet r0 to data/eye_answers.json ('-' means there is no figure)"""
import re
from eye import *
def main():
    if sys.argv[1]=='sheets':
        m=float(sys.argv[2]) if len(sys.argv)>2 else 14; R=pickle.load(open('work/buildings.pkl','rb'))
        q=sorted((r for r in R if r['area']>=m and (r['src']=='guess' or r['src']=='read' and r['c']<.8)),key=lambda r:-r['area']); print(len(q),'parts on',sheets('r',q))
    else:
        f='data/eye_answers.json'; E=json.load(open(f)) if os.path.exists(f) else {}; S=json.load(open(f'work/eye/{sys.argv[2]}.json'))
        for a in sys.argv[3:]:
            i,v=a.split('=')
            if not re.fullmatch(r'\d(\.5)?B?|-',v): sys.exit(f'{a}: write a number such as 2, 1.5 or 3B, or -')
            E[f'{S[int(i)][0]:.1f},{S[int(i)][1]:.1f}']=v
        open(f,'w').write('{\n'+',\n'.join(json.dumps(k)+': '+json.dumps(v) for k,v in E.items())+'\n}\n'); print(len(E),'readings')
if __name__=='__main__': main()
