% RUN_CASES  Replay whowhen's shared cases (tests/cases/<name>/{table.csv,args.json,expected.json})
%   through whowhen_report and require the decoded report to equal expected.json member by member,
%   every double bit for bit, and its printed text (rep.text) to equal expected.json's text. Prints PASS/FAIL per case and raises an error (non-zero exit under
%   octave --eval) when any case fails. The cases directory is WHOWHEN_CASES, else
%   <repo>/tests/cases relative to this file. Needs WHOWHEN_LIB and MOJOLEARN_CORE_LIB (README.md)
%   and a built MEX (build_whowhen).
%
%   cd matlab/whowhen; build_whowhen; run('tests/run_cases.m')
%
%   A script (not a function) so run() works on it; helpers live in this folder as
%   whowhen_read_csv.m and whowhen_compare.m. Its variables carry the prefix ww_.

% SPDX-FileCopyrightText: 2026 Andrew Hendel
% SPDX-License-Identifier: Apache-2.0
ww_here = fileparts(mfilename('fullpath'));
[~, ww_me] = fileparts(mfilename('fullpath'));
if isempty(ww_here) || ~strcmp(ww_me, 'run_cases')
  ww_here = pwd;                     % run() changes into the script's folder
end
addpath(fileparts(ww_here));
addpath(ww_here);
ww_cases = getenv('WHOWHEN_CASES');
if isempty(ww_cases)
  ww_cases = fullfile(ww_here, '..', '..', '..', 'tests', 'cases');
end
ww_list = dir(ww_cases);
ww_n = 0;
ww_failed = {};
for ww_k = 1:numel(ww_list)
  ww_name = ww_list(ww_k).name;
  ww_dir = fullfile(ww_cases, ww_name);
  if ~ww_list(ww_k).isdir || ww_name(1) == '.' || ~exist(fullfile(ww_dir, 'args.json'), 'file')
    continue;
  end
  ww_n = ww_n + 1;
  try
    ww_args = jsondecode(fileread(fullfile(ww_dir, 'args.json')));
    ww_data = whowhen_read_csv(fullfile(ww_dir, 'table.csv'));
    ww_dtc = ww_args.datetime_columns;
    if ischar(ww_dtc), ww_dtc = {ww_dtc}; end
    for ww_c = 1:numel(ww_dtc)
      if ~iscellstr(ww_data.(ww_dtc{ww_c}))
        error('datetime column %s was not read as text', ww_dtc{ww_c});
      end
    end
    ww_call = {'unit', ww_args.unit, 'time', ww_args.time, 'event', ww_args.event, ...
               'features', ww_args.features, 'repeats', ww_args.repeats, ...
               'random', ww_args.random, 'n_pairs', ww_args.n_pairs};
    if isfield(ww_args, 'horizon') && ~isempty(ww_args.horizon)
      ww_call(end + 1:end + 2) = {'horizon', ww_args.horizon};
    end
    ww_got = whowhen_report(ww_data, ww_call{:});
    ww_want = whowhen_decode(jsondecode(fileread(fullfile(ww_dir, 'expected.json'))));
    ww_msgs = whowhen_compare(ww_got, ww_want, 'report');
    if ~isfield(ww_got, 'text') || ~isfield(ww_want, 'text') || ~strcmp(ww_got.text, ww_want.text)
      ww_msgs{end + 1} = 'report.text: the printed report differs from expected.json''s text';
    end
  catch ww_err
    ww_msgs = {['error: ' ww_err.message]};
  end
  if isempty(ww_msgs)
    fprintf('PASS %s\n', ww_name);
  else
    fprintf('FAIL %s\n', ww_name);
    fprintf('     %s\n', ww_msgs{1:min(numel(ww_msgs), 10)});
    if numel(ww_msgs) > 10
      fprintf('     ... and %d more differences\n', numel(ww_msgs) - 10);
    end
    ww_failed{end + 1} = ww_name; %#ok<SAGROW>
  end
end
ww_cite = whowhen_cite();
if isempty(strfind(ww_cite, 'doi           = {10.48550/arXiv.2611.34493}')) || ...
    isempty(strfind(ww_cite, '@software{whowhen_software,')) || ~isempty(strfind(ww_cite, '@VERSION@'))
  fprintf('FAIL cite\n');
  ww_failed{end + 1} = 'cite';
else
  fprintf('PASS cite\n');
end
if ww_n == 0
  error('whowhen:cases', 'no cases found in %s', ww_cases);
end
fprintf('%d of %d cases passed\n', ww_n - numel(ww_failed), ww_n);
if ~isempty(ww_failed)
  error('whowhen:cases', 'cases failed: %s', strjoin(ww_failed, ', '));
end
