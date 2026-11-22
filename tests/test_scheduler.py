"""Regression coverage for the November scheduling failure and safe retries."""
from datetime import date
import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
s=load('run_omniprime_schedule')
b=load('fetch_backfill')

class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.weights=self.root/'weights.csv'
        self.write_weights(self.weights,[{'日期':'2026-10-20','代码':'000001.SZ','权重':'1'}])
        self.calendar=pd.DataFrame({'date':pd.bdate_range('2026-10-20','2026-12-31').strftime('%Y-%m-%d'),'is_trading_day':1})
    def write_weights(self,path,rows):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['日期','代码','权重']);w.writeheader();w.writerows(rows)
    def due(self,today):
        with patch.object(s,'MASTER_WEIGHTS',self.weights):return s.due_signal_dates(self.calendar,date.fromisoformat(today))
    def test_signal_day_morning_does_not_request_its_close(self):
        self.assertEqual(self.due('2026-11-03'),[])
    def test_next_morning_processes_completed_signal(self):
        self.assertEqual(self.due('2026-11-04'),['2026-11-03'])
    def test_restart_catches_both_missed_periods(self):
        self.assertEqual(self.due('2026-11-23'),['2026-11-03','2026-11-17'])
    def test_partial_same_month_fetch_is_not_empty(self):
        self.assertEqual(b.month_ranges('2026-11-03','2026-11-17'),[('2026-11-03','2026-11-17')])
    def test_partial_months_are_clipped(self):
        self.assertEqual(b.month_ranges('2026-10-26','2026-11-03'),[('2026-10-26','2026-10-31'),('2026-11-01','2026-11-03')])
    def test_invalid_date_interval_fails(self):
        with self.assertRaises(ValueError):b.month_ranges('2026-11-17','2026-11-03')
    def test_network_command_failure_is_retryable(self):
        with patch.object(s,'run',side_effect=subprocess.CalledProcessError(255,['ssh'])):
            with self.assertRaises(s.RetryableFailure):s.external_run(['ssh'])
    def test_calendar_database_disconnect_is_retryable(self):
        with patch.object(s,'DATA',self.root),patch.object(s,'refresh_calendar',side_effect=s.OperationalError(2003,'connection unavailable')):
            with self.assertRaises(s.RetryableFailure):s.load_calendar()
    def test_nonfinite_weight_rejected(self):
        rows=[{'日期':'2026-11-03','代码':f'{i:06}.SZ','权重':'0.01'} for i in range(100)]
        rows[0]['权重']='nan';self.write_weights(self.weights,rows)
        with self.assertRaises(RuntimeError):s.validate_new_weights(self.weights,['2026-11-03'])
    def test_valid_period_has_exactly_100_unique_holdings(self):
        rows=[{'日期':'2026-11-03','代码':f'{i:06}.SZ','权重':'0.01'} for i in range(100)]
        self.write_weights(self.weights,rows)
        self.assertEqual(len(s.validate_new_weights(self.weights,['2026-11-03'])),100)
    def test_intermediate_receipt_does_not_stop_job(self):
        with patch.object(s,'ssh',side_effect=['101\n日期: 2026-11-03\n错误: 无','102\n日期: 2026-11-17\n错误: 无']),patch.object(s.time,'sleep'):
            self.assertIn('2026-11-17',s.wait_for_receipt(100,'2026-11-17'))
    def test_conflicting_remote_period_never_overwritten(self):
        with patch.object(s,'ssh',side_effect=['100','different_hash existing.csv']),patch.object(s,'external_run') as run:
            with self.assertRaises(RuntimeError):s.upload_periods([self.weights])
            run.assert_not_called()
    def test_identical_remote_upload_can_resume_local_commit(self):
        with patch.object(s,'ssh',side_effect=['100',s.sha256(self.weights)+' existing.csv','']) as ssh,patch.object(s,'external_run') as run:
            self.assertEqual(s.upload_periods([self.weights]),0);run.assert_not_called()
            self.assertTrue(ssh.call_args.args[0].startswith('chmod 644 '))
    def test_publish_sets_reader_permissions_before_csv_becomes_visible(self):
        with patch.object(s,'ssh',side_effect=['100','','']) as ssh,patch.object(s,'external_run'):
            self.assertEqual(s.upload_periods([self.weights]),100)
            command=ssh.call_args.args[0]
            self.assertIn('chmod 644 ',command)
            self.assertLess(command.index('chmod 644 '),command.index(' && mv '))
    def test_receipt_read_error_is_not_treated_as_an_intermediate_success(self):
        with patch.object(s,'ssh',return_value='101\n最新日期: 2026-10-20\n错误:\n  - weights_20261117.csv: Permission denied\n提示:\n  无'),patch.object(s.time,'sleep') as sleep:
            with self.assertRaises(RuntimeError):s.wait_for_receipt(100,'2026-11-17')
            sleep.assert_not_called()
    def test_repaired_existing_upload_waits_past_its_stale_error_receipt(self):
        with patch.object(s,'ssh',side_effect=['101\n错误:\n  - Permission denied','102\n日期: 2026-11-17\n错误: 无']),patch.object(s.time,'sleep'):
            self.assertIn('2026-11-17',s.wait_for_receipt(0,'2026-11-17'))
    def wrapper(self,status,args=()):
        fake=self.root/'fake-python';fake.write_text(f'#!/bin/sh\nexit {status}\n');fake.chmod(0o700)
        env=os.environ.copy();env.update(OMNIPRIME_PROJECT=str(self.root),OMNIPRIME_PYTHON=str(fake),OMNIPRIME_STOP_FILE=str(self.root/'STOPPED'),OMNIPRIME_ALARM_FILE=str(self.root/'alarm.txt'))
        return subprocess.run(['bash',str(ROOT/'scripts/run_omniprime_schedule.sh'),*args],env=env,capture_output=True)
    def test_transient_failure_does_not_create_permanent_stop(self):
        self.assertEqual(self.wrapper(75).returncode,75)
        self.assertFalse((self.root/'STOPPED').exists())
        self.assertTrue((self.root/'outputs/omniprime_scheduler/RETRY_PENDING').exists())
        self.assertEqual(self.wrapper(0).returncode,0)
        self.assertFalse((self.root/'outputs/omniprime_scheduler/RETRY_PENDING').exists())
    def test_integrity_failure_still_stops(self):
        self.assertEqual(self.wrapper(2).returncode,2)
        self.assertTrue((self.root/'STOPPED').exists())
    def test_dry_run_failure_does_not_trip_stop(self):
        self.assertEqual(self.wrapper(2,['--dry-run']).returncode,2)
        self.assertFalse((self.root/'STOPPED').exists())

if __name__=='__main__':unittest.main()
