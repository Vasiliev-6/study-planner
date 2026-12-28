import unittest
import itertools
import random
import tempfile
import csv
from pathlib import Path
from datetime import date, datetime, timedelta
from main import (analyze_text, correct_text, parse_date, parse_minutes, make_slot,
                  overlaps, demo_data, schedule, verify_plan, select_optimal, capacity_to,
                  save_project, load_project, export_csv, safe_csv_cell, usable_slots)

TODAY = date(2026, 12, 29)
NOW = datetime(2026, 12, 29, 10, 0)

class PlannerTests(unittest.TestCase):
    def test_nlp(self):
        fixed, changes = correct_text('Написать реферат за 2 чса до завтр')
        result = analyze_text(fixed, TODAY)
        self.assertEqual(len(changes), 2)
        self.assertEqual(result['duration'], 2)
        self.assertEqual(result['deadline'], '30.12.2026')
        self.assertEqual(result['name'], 'Написать реферат')
        self.assertEqual(result['category'], 'Письменная работа')

    def test_invalid_inputs(self):
        for raw in ['-1','0','nan','abc','inf']:
            with self.assertRaises(ValueError): parse_minutes(raw)
        for raw in ['31.02.2027','28.12.2026','abc']:
            with self.assertRaises(ValueError): parse_date(raw,TODAY)
        for a,b in [('25:00','26:00'),('17:00','16:00'),('abc','16:00')]:
            with self.assertRaises(ValueError): make_slot('30.12.2026',a,b,TODAY)
        with self.assertRaises(ValueError): analyze_text('Реферат за -2 часа до завтра',TODAY)
        with self.assertRaises(ValueError): analyze_text('Реферат за 2 часа до 31.02.2027',TODAY)
        self.assertIsNone(analyze_text('Решить задачи до завтра',TODAY)['duration'])
        self.assertEqual(parse_minutes('1,5'),90)

    def test_demos(self):
        for n,expected in [(1,(2,2)),(2,(2,3)),(3,(2,2))]:
            tasks,slots=demo_data(n,TODAY)
            for algo,count in zip(['greedy','optimal'],expected):
                plan,selected,missed=schedule(tasks,slots,algo,NOW)
                self.assertEqual(len(selected),count)
                self.assertEqual(len(selected)+len(missed),len(tasks))
                self.assertFalse(verify_plan(tasks,slots,plan,selected,NOW))

    def test_overlap(self):
        a=make_slot('30.12.2026','15:00','17:00',TODAY)
        b=make_slot('30.12.2026','16:00','18:00',TODAY)
        self.assertTrue(overlaps([a,b]))
        with self.assertRaises(ValueError): schedule([], [a,b],'optimal',NOW)

    def test_split(self):
        d=TODAY+timedelta(days=1)
        task={'name':'Реферат','minutes':120,'deadline':d}
        slots=[make_slot(d.strftime('%d.%m.%Y'),a,b,TODAY) for a,b in [('12:00','13:00'),('15:00','16:00')]]
        plan,ids,_=schedule([task],slots,'optimal',NOW)
        self.assertEqual(len(plan),2); self.assertEqual(ids,[0]); self.assertFalse(verify_plan([task],slots,plan,ids,NOW))

    def test_optimal_against_brute_force(self):
        rng=random.Random(18)
        days=[TODAY+timedelta(days=i) for i in [1,2,3]]
        slots=[make_slot(d.strftime('%d.%m.%Y'),'12:00','14:00',TODAY) for d in days]
        for _ in range(100):
            tasks=[{'name':str(i),'minutes':rng.randrange(1,9)*30,'deadline':rng.choice(days)} for i in range(7)]
            best=0
            for n in range(1,len(tasks)+1):
                for ids in itertools.combinations(range(len(tasks)),n):
                    if all(sum(tasks[i]['minutes'] for i in ids if tasks[i]['deadline']<=d)<=capacity_to(slots,d) for d in days): best=max(best,n)
            self.assertEqual(len(select_optimal(tasks,slots)),best)

    def test_nlp_words_and_calendar(self):
        cases=[('Сделать презентацию за полтора часа к пятнице','Сделать презентацию',1.5,'01.01.2027'),
               ('Решить задачи 2 часа и 30 минут до 30 декабря','Решить задачи',2.5,'30.12.2026'),
               ('Прочитать учебник за полчаса через два дня','Прочитать учебник',.5,'31.12.2026'),
               ('Подготовиться к экзамену за 2 часа до 2027-01-03','Подготовиться к экзамену',2,'03.01.2027')]
        for raw,name,hours,deadline in cases:
            fixed,changes=correct_text(raw); self.assertFalse(changes)
            result=analyze_text(fixed,TODAY)
            self.assertEqual((result['name'],result['duration'],result['deadline']),(name,hours,deadline))

    def test_nlp_minutes_precision(self):
        for n in range(1,60):
            data=analyze_text(f'Прочитать учебник за {n} минут до завтра',TODAY)
            self.assertEqual(parse_minutes(format(data['duration'],'.15g')),n)

    def test_dynamic_correction(self):
        fixed,changes=correct_text('Подготовить рефеарт за два часа до завтра')
        self.assertIn('реферат',fixed); self.assertEqual(len(changes),1)
        self.assertEqual(analyze_text(fixed,TODAY)['category'],'Письменная работа')
        self.assertEqual(correct_text('Сделать презентацию по математике')[1],[])

    def test_nlp_ambiguous_and_invalid(self):
        for phrase in ['Реферат за 2 часа до завтра или послезавтра', 'Реферат за 0 часов до завтра',
                       'Реферат за 2 часа до 28.12.2026','Реферат через -2 дня за 1 час']:
            with self.assertRaises(ValueError): analyze_text(phrase,TODAY)

    def test_save_open(self):
        tasks,slots=demo_data(2,TODAY)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'проект.json'
            save_project(path,tasks,slots)
            actual_tasks,actual_slots=load_project(path)
            self.assertEqual(actual_tasks,tasks); self.assertEqual(actual_slots,slots)
            save_project(path,[],[]); self.assertEqual(load_project(path),([],[]))

    def test_project_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.json'; path.write_text('{"version":1,"tasks":[{"name":"bad","minutes":0,"deadline":"2027-01-01"}],"windows":[]}',encoding='utf-8')
            with self.assertRaises(ValueError): load_project(path)
            path.write_text('{"version":1,"tasks":[],"windows":[{"start":"2027-01-01T14:00","end":"2027-01-01T16:00"},{"start":"2027-01-01T15:00","end":"2027-01-01T17:00"}]}',encoding='utf-8')
            with self.assertRaises(ValueError): load_project(path)

    def test_csv_export(self):
        tasks,slots=demo_data(2,TODAY); plan,ids,missed=schedule(tasks,slots,'optimal',NOW)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'расписание.csv'; export_csv(path,tasks,plan,missed)
            with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.reader(f,delimiter=';'))
            self.assertEqual(len(rows),1+len(plan)+len(missed)); self.assertEqual(rows[0][0],'Статус'); self.assertEqual(rows[-1][0],'Не вмещается')
            self.assertEqual(safe_csv_cell('=SUM(1)'),"'=SUM(1)")

    def test_today_window_trim(self):
        start=datetime(2026,12,29,9); end=datetime(2026,12,29,11); now=datetime(2026,12,29,10,0,1)
        self.assertEqual(usable_slots([(start,end)],now),[(datetime(2026,12,29,10,1),end)])
        tasks=[{'name':'Урок','minutes':60,'deadline':TODAY}]
        self.assertEqual(schedule(tasks,[(start,end)],'optimal',now)[1],[])

    def test_adjacent_windows(self):
        d=TODAY+timedelta(days=1)
        slots=[make_slot(d.strftime('%d.%m.%Y'),a,b,TODAY) for a,b in [('12:00','13:00'),('13:00','14:00')]]
        self.assertFalse(overlaps(slots))
        tasks=[{'name':'Задача','minutes':120,'deadline':d}]; plan,ids,_=schedule(tasks,slots,'optimal',NOW)
        self.assertEqual(len(plan),2); self.assertEqual(verify_plan(tasks,slots,plan,ids,NOW),[])

if __name__=='__main__': unittest.main(verbosity=2)
