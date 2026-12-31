; Custom install step for Aristo.
;
; Model weights are NOT embedded inside Aristo-Setup-<ver>.exe (GitHub Releases
; enforces a 2 GB per-file limit). Instead, model assets can sit next to the
; installer ($EXEDIR) in any of these formats:
;   1. Flat GitHub Release files:  <model>__<batch>__<filename>
;      or package folders:         models\<model>\<batch>\<filename>
;      Placed in $INSTDIR\resources\models\<model>\<batch>\<filename> by the
;      bundled restore-halbana.ps1: hard-linked on the same NTFS volume, copied
;      from anywhere else (USB, network, read-only media). Sources are kept.
;   2. Legacy split model zip:
;        Aristo-Windows-models.zip.part00, .part01, ...
;      Reassembled and extracted into $INSTDIR\resources\models via tar.exe.
;
; If no model files are present next to the installer, installation completes
; cleanly without a blocking dialog; users can place model files (nested or
; flat prefixed) in $INSTDIR\resources\models afterwards.

; ---- Keep the user's documents during an update -------------------------------
;
; Up to 1.2.2 the documents live in <install>\resources\documents, and the OLD version's
; uninstaller, which runs first during an update, deletes that whole folder. So before it
; runs, the documents and their search index are renamed (same drive, instant) to
;   <install>.documents-N
; and the app imports them into its data folder on the next start (api/user-documents.js).
; If they cannot be moved, or the old version cannot be removed, the update stops with the
; documents back in place.

!macro customHeader
  !ifndef BUILD_UNINSTALLER
    Var oldUserDir
    Var oldMachineDir

    ; Stack: old install folder.
    Function setDocumentsAside
      Exch $R0
      Push $R1
      Push $R2
      Push $R3
      ${if} $R0 == ""
        Goto asideDone
      ${endif}
      RMDir "$R0\resources\documents" ; removes it only when it is empty
      IfFileExists "$R0\resources\documents\*.*" 0 asideDone

      StrCpy $R1 1
      asideName:
        IfFileExists "$R0.documents-$R1\*.*" 0 asideMove
        IntOp $R1 $R1 + 1
        Goto asideName

      asideMove:
        CreateDirectory "$R0.documents-$R1"
        ClearErrors
        Rename "$R0\resources\documents" "$R0.documents-$R1\documents"
        IfErrors 0 asideIndex
          RMDir "$R0.documents-$R1"
          MessageBox MB_OK|MB_ICONSTOP "Aristo was not updated, and nothing was changed.$\r$\n$\r$\nYour documents are in use by another program. Close it and run the installer again.$\r$\n$\r$\n$R0\resources\documents" /SD IDOK
          SetErrorLevel 3
          Quit

      asideIndex:
        FindFirst $R2 $R3 "$R0\resources\.embed_cache_*"
        asideNext:
          StrCmp $R3 "" asideIndexDone
          Rename "$R0\resources\$R3" "$R0.documents-$R1\$R3"
          FindNext $R2 $R3
          Goto asideNext
        asideIndexDone:
        FindClose $R2

      asideDone:
      ClearErrors
      Pop $R3
      Pop $R2
      Pop $R1
      Pop $R0
    FunctionEnd

    ; Stack: old install folder. Undoes the last setDocumentsAside.
    Function putDocumentsBack
      Exch $R0
      Push $R1
      Push $R2
      Push $R3
      ${if} $R0 == ""
        Goto backDone
      ${endif}
      StrCpy $R1 0
      backLast:
        IntOp $R2 $R1 + 1
        IfFileExists "$R0.documents-$R2\*.*" 0 backMove
        StrCpy $R1 $R2
        Goto backLast
      backMove:
        IntCmp $R1 0 backDone
        IfFileExists "$R0\resources\documents\*.*" backDone
        CreateDirectory "$R0\resources"
        Rename "$R0.documents-$R1\documents" "$R0\resources\documents"
        FindFirst $R2 $R3 "$R0.documents-$R1\.embed_cache_*"
        backNext:
          StrCmp $R3 "" backIndexDone
          Rename "$R0.documents-$R1\$R3" "$R0\resources\$R3"
          FindNext $R2 $R3
          Goto backNext
        backIndexDone:
        FindClose $R2
        RMDir "$R0.documents-$R1"
      backDone:
      ClearErrors
      Pop $R3
      Pop $R2
      Pop $R1
      Pop $R0
    FunctionEnd

    ; Runs before the "install" section, which starts with the old version's uninstaller.
    Section "-KeepDocuments"
      StrCpy $oldUserDir ""
      StrCpy $oldMachineDir ""

      ; A silent update of an all-users install restarts itself elevated; that run does the work.
      ${if} $hasPerMachineInstallation == "1"
      ${andIf} ${Silent}
        ${ifNot} ${UAC_IsAdmin}
          Goto keepDone
        ${endif}
        ReadRegStr $oldMachineDir HKLM "${INSTALL_REGISTRY_KEY}" InstallLocation
      ${endif}
      ${if} $installMode == "all"
        ReadRegStr $oldMachineDir HKLM "${INSTALL_REGISTRY_KEY}" InstallLocation
      ${endif}
      ReadRegStr $oldUserDir HKCU "${INSTALL_REGISTRY_KEY}" InstallLocation

      ${if} "$oldUserDir$oldMachineDir" != ""
        !insertmacro CHECK_APP_RUNNING
        Push $oldUserDir
        Call setDocumentsAside
        Push $oldMachineDir
        Call setDocumentsAside
      ${endif}
      keepDone:
      ClearErrors
    SectionEnd
  !endif
!macroend

; Same as the default check, but puts the documents back before giving up.
!macro checkOldVersionRemoved
  IfErrors 0 +3
    DetailPrint `Uninstall was not successful. Not able to launch uninstaller!`
    Return
  ${if} $R0 != 0
    Push $oldUserDir
    Call putDocumentsBack
    Push $oldMachineDir
    Call putDocumentsBack
    MessageBox MB_OK|MB_ICONEXCLAMATION "$(uninstallFailed): $R0" /SD IDOK
    DetailPrint `Uninstall was not successful. Uninstaller error code: $R0.`
    SetErrorLevel 2
    Quit
  ${endif}
!macroend

!macro customUnInstallCheck
  !insertmacro checkOldVersionRemoved
!macroend

!macro customUnInstallCheckCurrentUser
  !insertmacro checkOldVersionRemoved
!macroend

!macro customInstall
  CreateDirectory "$INSTDIR\resources\models"

  ; Tell the app where the old version was, in case this one goes to another folder.
  ${if} "$oldUserDir$oldMachineDir" != ""
    FileOpen $0 "$INSTDIR\resources\previous-install.txt" w
    FileWriteUTF16LE /BOM $0 "$oldUserDir$\r$\n$oldMachineDir$\r$\n"
    FileClose $0
  ${endif}

  ; 1. Place any model packages sitting next to the installer.
  ;    "$EXEDIR\." and not "$EXEDIR": when the installer sits in a drive root, $EXEDIR
  ;    can end in a backslash, which would escape the closing quote of the argument.
  IfFileExists "$INSTDIR\resources\restore-halbana.ps1" 0 checkLegacyZip
    DetailPrint "Checking $EXEDIR for Aristo model files..."
    nsExec::ExecToLog '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\resources\restore-halbana.ps1" -SourceDir "$EXEDIR\." -DestDir "$INSTDIR\resources\models" -Quiet'
    Pop $0
    StrCmp $0 "0" checkLegacyZip
      DetailPrint "Aristo: restore-halbana.ps1 exited with code $0 (you can re-run resources\restore-halbana.bat later)."
      StrCmp $0 "2" 0 +3
        MessageBox MB_OK|MB_ICONEXCLAMATION "Aristo was installed, but the model files were not copied: there is not enough free disk space.$\r$\n$\r$\nFree some space and run the installer again." /SD IDOK
        Goto checkLegacyZip
      MessageBox MB_OK|MB_ICONEXCLAMATION "Aristo was installed, but the model files next to the installer could not be copied.$\r$\n$\r$\nCopy the model folders by hand into:$\r$\n$INSTDIR\resources\models" /SD IDOK

  checkLegacyZip:
  ; 2. Legacy Aristo-Windows-models.zip.partNN support (if present next to installer)
  IfFileExists "$EXEDIR\Aristo-Windows-models.zip.part00" 0 done
    DetailPrint "Assembling Aristo model from legacy split zip parts..."
    nsExec::ExecToLog 'cmd /c copy /b "$EXEDIR\Aristo-Windows-models.zip.part*" "$PLUGINSDIR\models.zip"'
    Pop $0
    IfFileExists "$PLUGINSDIR\models.zip" 0 mergeFailed
    IfFileExists "$SYSDIR\tar.exe" 0 noTar
      DetailPrint "Extracting model into $INSTDIR\resources\models (this can take a few minutes)..."
      nsExec::ExecToLog '"$SYSDIR\tar.exe" -xf "$PLUGINSDIR\models.zip" -C "$INSTDIR\resources\models"'
      Pop $0
      Delete "$PLUGINSDIR\models.zip"
      IfFileExists "$INSTDIR\resources\models\*.gguf" done extractFailed
    extractFailed:
      DetailPrint "Aristo: legacy model extraction failed."
      Goto done
    noTar:
      DetailPrint "Aristo: Windows tar.exe was not found; skipping legacy zip extraction."
      Goto done
    mergeFailed:
      DetailPrint "Aristo: could not assemble legacy model zip parts."
      Goto done

  done:
!macroend
