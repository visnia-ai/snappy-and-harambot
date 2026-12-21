"""Seven. Stand layer, stepped once per 20 ms control cycle. No device I/O."""
import math

def ramp(x):
    x = max(0., min(1., x))
    return x*x*(3-2*x)

def score(u, seconds=0.):
    """u is progress along the reversible 5 s approach, in seconds."""
    b = seconds/.48
    def phrase(a, h, k, z):
        return ramp((b-a)/(h-a))-ramp((b-k)/(z-k))
    active = phrase(0,4,120,127)
    drop = phrase(21,24,53,56)+phrase(69,72,115,119)
    lift = phrase(21,24,27,30)+phrase(38,40,42,45)
    watch = phrase(54,58,63,66)
    half = math.cos(math.pi*b)
    nod = (1-drop)*.10*half + drop*.16*math.cos(2*math.pi*b)
    right = lift*(.78+.022*half)+.92*phrase(69,72,118,121)
    roll = 6.8755+92.1245*ramp((u-.5)/1.1)-96*ramp((u-2.85)/1.05)
    pitch = -97*ramp((u-1.55)/1.35)+(6+.75*half*ramp(b/3)*ramp((126-b)/4))*ramp((u-3.88)/.75)
    return (math.radians(roll),math.radians(pitch),-.5*(1-ramp(u/.52)),
            math.radians(-6.8755-128.1245*right),0.,
            math.radians(9*ramp((u-1)/2)+30*active*(.15+.12*watch+nod*(1-.65*watch))))

class DJ:
    ready_limit = 45 * 50
    ready_extension = 15 * 50
    tail_limit = 15 * 50
    return_limit = 8 * 50

    names = ('left_shoulder_roll','left_shoulder_pitch','left_elbow','right_shoulder_roll','neck_yaw','neck_pitch')
    def __init__(self,joints):
        names = [j['name'] for j in joints]
        self.ids = tuple(names.index(n) for n in self.names)
        self.stage = 'stand'
        self.step = self.quiet = self.age = 0
        self.song = self.last = 0.
        self.session = None
        self.ticks = 0
        self.ready_age = self.tail_age = self.return_age = 0
        self.ready_budget = self.ready_limit
        self.extended = False
        self.measured = None
        self.reason = ''
        self.bounds = [(joints[i]['lo'],joints[i]['hi']) for i in self.ids]
        self.available = all(lo <= a and hi >= b for (lo,hi),(a,b) in zip(self.bounds,
            [(0,1.73),(-1.70,0),(-.51,0),(-2.18,0),(0,0),(0,.35)]))

    @property
    def ready_seconds(self):
        return math.ceil((self.ready_budget - self.ready_age) / 50) if self.stage == 'ready' else None

    def command(self, session, action, seconds=0.):
        if not self.available or session is None: return
        if action=='prepare' and self.stage=='stand':
            self.stage='preparing'
            self.session=session
            self.reason=''
            self.ticks=self.ready_age=self.tail_age=self.quiet=0
            self.ready_budget = self.ready_limit
            self.extended = False
            self.last=self.song=0.
        if self.session!=session: return
        if action=='return':
            self.retreat('requested')
        elif action == 'extend' and self.stage == 'ready' and not self.extended:
            self.ready_budget += self.ready_extension
            self.extended = True
        elif action=='play' and self.stage in ('ready','playing'):
            if (not math.isfinite(seconds) or not 0<=seconds<=61.44 or
                (self.stage=='ready' and seconds>.4) or seconds<self.last-.06 or seconds>self.last+.36):
                self.retreat('clock discontinuity')
                return
            self.stage='playing'
            self.last=self.song=max(seconds,self.last)
        elif action=='tail' and self.stage=='playing':
            if self.last<61.: self.retreat('early end')
            else: self.stage='tail'; self.song=61.44
        elif action=='keep' and self.stage=='playing':
            self.retreat('missing music')
        self.age=0

    def retreat(self, reason):
        if self.stage not in ('stand', 'returning', 'fault'):
            self.stage='returning'
            self.reason=reason
            self.quiet = self.return_age = 0
            self.song=0.

    def observe(self,q,gravity):
        self.measured=tuple(q[i] for i in self.ids)
        if self.stage in ('stand', 'fault'): return
        self.age+=1
        self.ticks+=1
        if self.age>14: self.retreat('lost DJ heartbeat')
        if self.ticks>7500: self.retreat('take timeout')
        if self.stage=='playing':
            self.song=min(61.44,self.last+.02*min(5,self.age-1))
        if self.stage=='preparing':
            err=max(abs(a-b) for a,b in zip(self.measured,score(5)) )
            self.quiet=self.quiet+1 if self.step>=249 and err<.10 and gravity[2]<-.994 else 0
            if self.quiet>=12: self.stage='ready'
            elif self.ticks>350: self.retreat('hover unconfirmed')
        if self.stage == 'ready':
            self.ready_age += 1
            if self.ready_age >= self.ready_budget: self.retreat('framing expired')
        if self.stage == 'tail':
            self.tail_age += 1
            if self.tail_age >= self.tail_limit: self.retreat('tail expired')
        if self.stage == 'returning':
            self.return_age += 1
            if self.return_age >= self.return_limit:
                self.stage = 'fault'
                self.reason = 'Return did not settle · support Harambot before Stop'

    def apply(self, pose, previous, desired):
        if self.stage=='stand': return desired
        # A new Stand session or the balance controller owns the targets here.
        if self.session != pose.session or pose.recovery:
            self.retreat('Stand interrupted')
            pose.limited.difference_update(self.ids)
            return desired
        if self.stage == 'fault':
            out = desired.copy()
            for i in self.ids:
                pose.limited.add(i)
                out[i] = previous[i]
            return out
        if self.stage=='preparing': self.step=min(250,self.step+1)
        if self.stage=='returning': self.step=max(0,self.step-1)
        out=desired.copy()
        goal=score(self.step/50,self.song)
        for k,(i,v) in enumerate(zip(self.ids,goal)):
            pose.limited.add(i)
            cap=.034 if k>=4 else .064
            out[i]=previous[i]+max(-cap,min(cap,v-previous[i]))
        if self.stage=='returning' and self.step==0:
            err=max(abs(a-b) for a,b in zip(self.measured or previous,goal))
            self.quiet=self.quiet+1 if err<.12 else 0
            if self.quiet>=10:
                self.stage='stand'
                self.session=None
                pose.limited.difference_update(self.ids)
        return out
