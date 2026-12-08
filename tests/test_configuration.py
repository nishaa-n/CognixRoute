from backend.app import configuration, providers


def test_configuration_is_project_relative_even_with_wrong_cwd(tmp_path,monkeypatch):
    root=tmp_path/'project';root.mkdir()
    env=root/'.env';env.write_text('GEMINI_API_KEY=original-private-value\nGEMINI_LIGHT_MODEL=model-a\n')
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(configuration,'PROJECT_ROOT',root)
    monkeypatch.delenv('NEUROROUTE_ENV_FILE',raising=False)
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    state=configuration.load_environment()
    assert state['key_configured'] and state['env_file']==str(env)
    assert 'original-private-value' not in str(state)


def test_blank_template_does_not_erase_shell_key(tmp_path,monkeypatch):
    env=tmp_path/'.env';env.write_text('GEMINI_API_KEY=\n')
    monkeypatch.setenv('GEMINI_API_KEY','working-shell-value')
    info=configuration.load_environment(env)
    assert info['key_configured'] and info['key_source']=='process environment'


def test_missing_env_is_reported_and_no_file_is_created(tmp_path,monkeypatch):
    env=tmp_path/'missing.env'
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    info=configuration.load_environment(env)
    assert not info['env_exists'] and not info['key_configured'] and not env.exists()


def test_restored_key_invalidates_stale_health(tmp_path,monkeypatch):
    env=tmp_path/'.env';env.write_text('GEMINI_API_KEY=recovered-value\n')
    monkeypatch.setattr(providers,'ENV_FILE',env)
    providers.STATE['old-model']={'status':'auth_error'}
    info=providers.reload_env()
    assert info['key_configured'] and info['changed'] and not providers.STATE
    assert 'recovered-value' not in str(info)


def test_transient_failure_is_not_reported_as_healthy(monkeypatch):
    monkeypatch.setenv('GEMINI_API_KEY','dummy')
    providers.record_success('test-model',12)
    providers.record_failure('test-model',providers.ProviderError('timeout','Timeout'))
    health=providers.model_health('test-model')
    assert health['status']=='degraded'
    assert providers.availability('test-model')[0]  # still eligible for a bounded recovery attempt
